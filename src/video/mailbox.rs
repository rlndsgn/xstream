use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

struct MailboxInner<T> {
    frame: Option<T>,
    wake_gen: u64,
    waiters: u32,
}

/// 1-slot Latest-Frame Mailbox between the Video Decode Thread and the Render Thread.
///
/// Guarantees **zero latency drift**: whenever a newer decoded frame arrives before the previous
/// one was presented, the older frame is atomically dropped (releasing its hardware `VASurfaceID`
/// or `CVPixelBuffer` back to the decoder pool immediately).
///
/// Uses an OS-native `Condvar` (Linux futex) so `publish()` wakes the main render thread in
/// ~0.02 ms instead of waiting inside SDL2's internal 1 ms `SDL_WaitEventTimeout` polling loop.
pub struct FrameMailbox<T> {
    inner: Mutex<MailboxInner<T>>,
    cvar: Condvar,
    pushed: AtomicU64,
    dropped_stale: AtomicU64,
    taken: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MailboxStats {
    pub pushed: u64,
    pub dropped_stale: u64,
    pub taken: u64,
}

impl<T> Default for FrameMailbox<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FrameMailbox<T> {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(MailboxInner {
                frame: None,
                wake_gen: 0,
                waiters: 0,
            }),
            cvar: Condvar::new(),
            pushed: AtomicU64::new(0),
            dropped_stale: AtomicU64::new(0),
            taken: AtomicU64::new(0),
        }
    }

    /// Publishes a newly decoded frame and immediately wakes any thread waiting in
    /// `wait_for_frame_or_wake`. Returns `true` if an older unpresented frame was replaced.
    pub fn publish(&self, frame: T) -> bool {
        let (replaced, has_waiter) = {
            let mut guard = self.inner.lock().expect("FrameMailbox mutex poisoned");
            guard.wake_gen = guard.wake_gen.wrapping_add(1);
            let old = guard.frame.replace(frame);
            (old, guard.waiters > 0)
        };
        if has_waiter {
            self.cvar.notify_one();
        }

        // Drop replaced frame outside the lock so AVFrame / CVPixelBuffer release never blocks reader.
        let was_replaced = replaced.is_some();
        drop(replaced);

        self.pushed.fetch_add(1, Ordering::Relaxed);
        if was_replaced {
            self.dropped_stale.fetch_add(1, Ordering::Relaxed);
        }
        was_replaced
    }

    /// Wakes a waiting render thread immediately without publishing a video frame (e.g. session
    /// ended, OS sleep/wake notification, or boot console milestone).
    pub fn notify_wake(&self) {
        let has_waiter = {
            let mut guard = self.inner.lock().expect("FrameMailbox mutex poisoned");
            guard.wake_gen = guard.wake_gen.wrapping_add(1);
            guard.waiters > 0
        };
        if has_waiter {
            self.cvar.notify_one();
        }
    }

    /// Blocks cleanly in the kernel until a frame is ready, `notify_wake()` fires, or `timeout`
    /// elapses. Returns `true` if a frame is currently available in the slot.
    pub fn wait_for_frame_or_wake(&self, timeout: Duration, last_wake_gen: &mut u64) -> bool {
        let mut guard = self.inner.lock().expect("FrameMailbox mutex poisoned");
        let observed = *last_wake_gen;
        if guard.frame.is_some() || guard.wake_gen != observed {
            *last_wake_gen = guard.wake_gen;
            return guard.frame.is_some();
        }
        guard.waiters = guard.waiters.saturating_add(1);
        let (mut guard, _) = self
            .cvar
            .wait_timeout_while(guard, timeout, |st| {
                st.frame.is_none() && st.wake_gen == observed
            })
            .expect("FrameMailbox condvar poisoned");
        guard.waiters = guard.waiters.saturating_sub(1);
        *last_wake_gen = guard.wake_gen;
        guard.frame.is_some()
    }

    /// Takes the latest available decoded frame, if any.
    pub fn take_latest(&self) -> Option<T> {
        let item = {
            let mut guard = self.inner.lock().expect("FrameMailbox mutex poisoned");
            guard.frame.take()
        };
        if item.is_some() {
            self.taken.fetch_add(1, Ordering::Relaxed);
        }
        item
    }

    pub fn stats(&self) -> MailboxStats {
        MailboxStats {
            pushed: self.pushed.load(Ordering::Relaxed),
            dropped_stale: self.dropped_stale.load(Ordering::Relaxed),
            taken: self.taken.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn replaces_stale_frame_without_accumulating_latency() {
        let mb = FrameMailbox::new();
        assert!(!mb.publish(1u32));
        assert!(mb.publish(2u32));
        assert!(mb.publish(3u32));

        assert_eq!(mb.take_latest(), Some(3));
        assert_eq!(mb.take_latest(), None);

        let st = mb.stats();
        assert_eq!(st.pushed, 3);
        assert_eq!(st.dropped_stale, 2);
        assert_eq!(st.taken, 1);
    }

    #[test]
    fn condvar_wakes_immediately_on_publish_and_notify() {
        let mb = Arc::new(FrameMailbox::<u32>::new());
        let mb_bg = Arc::clone(&mb);
        let mut wake_gen = 0u64;

        let t0 = Instant::now();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            mb_bg.publish(42);
        });
        let has_frame = mb.wait_for_frame_or_wake(Duration::from_millis(200), &mut wake_gen);
        h.join().unwrap();
        assert!(has_frame);
        assert!(t0.elapsed() < Duration::from_millis(100));
        assert_eq!(mb.take_latest(), Some(42));

        // notify_wake wakes without a frame
        let mb_bg2 = Arc::clone(&mb);
        let t1 = Instant::now();
        let h2 = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            mb_bg2.notify_wake();
        });
        let has_frame2 = mb.wait_for_frame_or_wake(Duration::from_millis(200), &mut wake_gen);
        h2.join().unwrap();
        assert!(!has_frame2);
        assert!(t1.elapsed() < Duration::from_millis(100));
    }
}
