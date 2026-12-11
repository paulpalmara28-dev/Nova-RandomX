use std::cell::Cell;
use std::io;

thread_local! {
    // A FullLoop keeps ownership while its entry point is callable. Returning
    // the page afterwards gives each worker at most one cached RX allocation.
    static CACHED_PAGE: Cell<Option<platform::Page>> = const { Cell::new(None) };
}

pub(super) struct ReusableCode(Option<platform::Page>);

impl ReusableCode {
    pub(super) fn new(bytes: &[u8]) -> io::Result<(Self, *const u8)> {
        let previous = CACHED_PAGE.try_with(Cell::take).ok().flatten();
        let page = platform::Page::publish(previous, bytes)?;
        let entry = page.entry();
        Ok((Self(Some(page)), entry))
    }
}

impl Drop for ReusableCode {
    fn drop(&mut self) {
        let page = self.0.take();
        let _ = CACHED_PAGE.try_with(|slot| slot.set(page));
    }
}

fn capacity(bytes: &[u8]) -> usize {
    bytes.len().max(4096).next_power_of_two()
}

#[cfg(windows)]
mod platform {
    use super::capacity;
    use std::ffi::c_void;
    use std::io;
    use std::ptr::{self, NonNull};

    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(
            address: *mut c_void,
            size: usize,
            kind: u32,
            protection: u32,
        ) -> *mut c_void;
        fn VirtualProtect(address: *mut c_void, size: usize, protection: u32, old: *mut u32)
        -> i32;
        fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
        fn FlushInstructionCache(process: *mut c_void, address: *const c_void, size: usize) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
    }

    pub(super) struct Page {
        address: NonNull<u8>,
        len: usize,
    }

    impl Page {
        pub(super) fn publish(previous: Option<Self>, bytes: &[u8]) -> io::Result<Self> {
            let page = if let Some(page) = previous.filter(|page| page.len >= bytes.len()) {
                page.protect(PAGE_READWRITE)?;
                page
            } else {
                let len = capacity(bytes);
                // Allocate committed private pages initially writable and non-executable.
                let address = unsafe {
                    VirtualAlloc(ptr::null_mut(), len, MEM_COMMIT_RESERVE, PAGE_READWRITE)
                };
                let address = NonNull::new(address.cast()).ok_or_else(io::Error::last_os_error)?;
                Self { address, len }
            };
            // This is the sole owner and the entire destination is writable.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), page.address.as_ptr(), bytes.len()) };
            page.protect(PAGE_EXECUTE_READ)?;
            // Windows requires a cache flush after publishing modified executable code.
            if unsafe {
                FlushInstructionCache(
                    GetCurrentProcess(),
                    page.address.as_ptr().cast(),
                    bytes.len(),
                )
            } == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(page)
        }

        pub(super) fn entry(&self) -> *const u8 {
            self.address.as_ptr()
        }

        fn protect(&self, protection: u32) -> io::Result<()> {
            let mut old = 0;
            // The allocation is owned exclusively and has no outstanding calls.
            if unsafe {
                VirtualProtect(self.address.as_ptr().cast(), self.len, protection, &mut old)
            } == 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Drop for Page {
        fn drop(&mut self) {
            // MEM_RELEASE requires the original allocation address and a size of zero.
            unsafe { VirtualFree(self.address.as_ptr().cast(), 0, MEM_RELEASE) };
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::capacity;
    use memmap2::{Mmap, MmapMut};
    use std::{io, marker::PhantomData};

    // Keep the writable/execute transitions and execution on the owning worker.
    pub(super) struct Page(Mmap, PhantomData<*mut ()>);

    impl Page {
        pub(super) fn publish(previous: Option<Self>, bytes: &[u8]) -> io::Result<Self> {
            let mut writable = match previous {
                Some(Self(mapping, _)) if mapping.len() >= bytes.len() => mapping.make_mut()?,
                _ => MmapMut::map_anon(capacity(bytes))?,
            };
            writable[..bytes.len()].copy_from_slice(bytes);
            let executable = writable.make_exec()?;
            // Serialize the x86 instruction stream before entering rewritten code.
            std::hint::black_box(std::arch::x86_64::__cpuid(0));
            Ok(Self(executable, PhantomData))
        }

        pub(super) fn entry(&self) -> *const u8 {
            self.0.as_ptr()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_page_executes_the_replacement() {
        fn compile(value: u8) -> (ReusableCode, *const u8) {
            ReusableCode::new(&[0xb8, value, 0, 0, 0, 0xc3]).unwrap()
        }
        fn call(entry: *const u8) -> u32 {
            // The page owner is live and the generated code is mov eax, imm32; ret.
            let function: unsafe extern "C" fn() -> u32 = unsafe { std::mem::transmute(entry) };
            unsafe { function() }
        }
        let (first, first_entry) = compile(3);
        assert_eq!(call(first_entry), 3);
        drop(first);
        let (_second, second_entry) = compile(5);
        assert_eq!(second_entry, first_entry);
        assert_eq!(call(second_entry), 5);
    }
}
