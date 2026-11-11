// SPDX-License-Identifier: Apache-2.0
// Copyright (c) Microsoft Corporation.

//! Guest wall-clock time from the host.
//!
//! A kata UVM boots with CLOCK_REALTIME at the Unix epoch. The NVIDIA driver
//! then floods `secTimerNs < osTimeNs` assertions because the OS clock trails
//! the GPU's timer, and inside the container anything that checks timestamps
//! (TLS certificate validity, package managers) fails.
//!
//! The KVM PTP clock (`ptp_kvm`, /dev/ptp0) exposes the host's wall time to
//! the guest without network or NTP. Copying it into CLOCK_REALTIME before the
//! driver loads fixes both. The container shares the kernel, so its clock is
//! fixed too.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;

const PTP_DEV: &str = "/dev/ptp0";

/// POSIX dynamic clock id of an open PTP character device:
/// `FD_TO_CLOCKID(fd) = ((~fd) << 3) | CLOCKFD`, with `CLOCKFD == 3`.
fn fd_to_clockid(fd: i32) -> libc::clockid_t {
    ((!fd) << 3) | 3
}

/// Best effort: a guest without `ptp_kvm` keeps its clock and boots as before.
pub fn sync_from_host() {
    sync_from(PTP_DEV);
}

fn sync_from(dev: &str) {
    match read_ptp(dev).and_then(|ts| set_realtime(&ts).map(|()| ts.tv_sec)) {
        Ok(secs) => info!("time: CLOCK_REALTIME set from {dev}: {secs} s since the epoch"),
        Err(e) => info!("time: guest clock unchanged ({dev}: {e})"),
    }
}

fn read_ptp(dev: &str) -> io::Result<libc::timespec> {
    let file = File::open(dev)?;
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the clock id comes from `file`, which stays open for the call,
    // and `ts` is a valid out-parameter.
    check(unsafe { libc::clock_gettime(fd_to_clockid(file.as_raw_fd()), &mut ts) }).map(|()| ts)
}

fn set_realtime(ts: &libc::timespec) -> io::Result<()> {
    // SAFETY: `ts` is a valid timespec.
    check(unsafe { libc::clock_settime(libc::CLOCK_REALTIME, ts) })
}

fn check(rc: libc::c_int) -> io::Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fd_to_clockid_matches_posix_macro() {
        assert_eq!(fd_to_clockid(0), -5);
        assert_eq!(fd_to_clockid(3), -29);
    }

    #[test]
    fn test_check() {
        assert!(check(0).is_ok());
        assert!(check(-1).is_err());
    }

    #[test]
    fn test_read_ptp_missing_device() {
        let err = read_ptp("/nonexistent/ptp0").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    #[cfg_attr(miri, ignore = "miri cannot emulate dynamic POSIX clocks")]
    fn test_read_ptp_rejects_a_non_ptp_device() {
        assert!(read_ptp("/dev/null").is_err());
    }

    /// Never fails: without a usable PTP clock the guest clock is left alone,
    /// and with one (as root) it is set to the host's time.
    #[test]
    #[cfg_attr(miri, ignore = "miri cannot emulate dynamic POSIX clocks")]
    fn test_sync_is_best_effort() {
        sync_from("/nonexistent/ptp0");
        sync_from("/dev/null");
        sync_from_host();
    }

    /// Writes back the current time, so the test is harmless when run as root.
    #[test]
    #[cfg_attr(miri, ignore = "miri cannot emulate clock_settime")]
    fn test_set_realtime_needs_privilege_only() {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `now` is a valid out-parameter.
        check(unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut now) }).unwrap();
        let result = set_realtime(&now);
        assert!(result
            .as_ref()
            .map_or_else(|e| e.kind() == io::ErrorKind::PermissionDenied, |()| true));
    }
}
