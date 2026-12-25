use super::{ContextHandle, DevicePtr, MatrixWeights, check};
use anyhow::{Context, Result};
use libloading::Library;
use std::{
    cell::Cell,
    env::{self, VarError},
    ffi::c_void,
    mem::size_of_val,
    ptr::{copy_nonoverlapping, null_mut},
    rc::Rc,
};

pub(super) const CTX_MAP_HOST: u32 = 8;
const HOST_ALLOC_DEVICE_MAP: u32 = 2;
const MIB: usize = 1024 * 1024;
const BUDGET_ENV: &str = "DORY_CUDA_WEIGHT_VRAM_MIB";

type FreeHost = unsafe extern "system" fn(*mut c_void) -> i32;

pub(super) struct WeightBudget {
    remaining: Cell<usize>,
    alloc: unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32,
    device_ptr: unsafe extern "system" fn(*mut DevicePtr, *mut c_void, u32) -> i32,
    free: FreeHost,
}

impl WeightBudget {
    pub(super) fn load(library: &Library) -> Result<Option<Self>> {
        let limit = match env::var(BUDGET_ENV) {
            Err(VarError::NotPresent) => return Ok(None),
            value => value?,
        };
        let limit = limit.parse::<usize>().ok();
        let bytes = limit
            .and_then(|mib| mib.checked_mul(MIB))
            .with_context(|| format!("{BUDGET_ENV} must be a nonnegative size in MiB"))?;
        eprintln!(
            "CUDA weight VRAM budget: {} MiB; excess weights use mapped host memory",
            bytes / MIB
        );
        Ok(Some(unsafe {
            Self {
                remaining: Cell::new(bytes),
                alloc: *library.get(b"cuMemHostAlloc\0")?,
                device_ptr: *library.get(b"cuMemHostGetDevicePointer_v2\0")?,
                free: *library.get(b"cuMemFreeHost\0")?,
            }
        }))
    }

    pub(super) fn upload(
        &self,
        context: &Rc<ContextHandle>,
        weights: &[u16],
    ) -> Result<MatrixWeights> {
        let bytes = size_of_val(weights);
        let remaining = self.remaining.get();
        if let Some(remaining) = remaining.checked_sub(bytes) {
            let allocation = MatrixWeights::device(context, weights)?;
            self.remaining.set(remaining);
            return Ok(allocation);
        }
        let mut host = null_mut();
        check(
            unsafe { (self.alloc)(&mut host, bytes, HOST_ALLOC_DEVICE_MAP) },
            "allocate pinned CUDA host weights",
        )?;
        let mut allocation = MappedWeights {
            host,
            device_ptr: 0,
            free: self.free,
            _context: Rc::clone(context),
        };
        check(
            unsafe { (self.device_ptr)(&mut allocation.device_ptr, host, 0) },
            "map pinned CUDA host weights",
        )?;
        unsafe { copy_nonoverlapping(weights.as_ptr(), host.cast::<u16>(), weights.len()) };
        Ok(MatrixWeights::Mapped(allocation))
    }
}

pub(super) struct MappedWeights {
    host: *mut c_void,
    pub(super) device_ptr: DevicePtr,
    free: FreeHost,
    _context: Rc<ContextHandle>,
}

impl Drop for MappedWeights {
    fn drop(&mut self) {
        unsafe { (self.free)(self.host) };
    }
}
