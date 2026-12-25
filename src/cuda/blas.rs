use super::{DevicePtr, Handle};
use anyhow::{Context, Result, ensure};
use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library,
};
use std::{ffi::c_void, path::Path, ptr::null_mut};

const OP_N: i32 = 0;
const OP_T: i32 = 1;
const BF16: i32 = 14;
const F32: i32 = 0;
const COMPUTE_F32: i32 = 68;
const DEFAULT_GEMM: i32 = -1;

type Gemm = unsafe extern "system" fn(
    Handle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
) -> i32;

pub(super) struct Blas {
    handle: Handle,
    destroy: unsafe extern "system" fn(Handle) -> i32,
    gemm: Gemm,
    _library: Library,
}

impl Blas {
    pub(super) fn load() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("DORY_CUBLAS_DLL") else {
            return Ok(None);
        };
        let path = Path::new(&path);
        ensure!(
            path.is_absolute(),
            "DORY_CUBLAS_DLL must be an absolute path"
        );
        let library = unsafe {
            Library::load_with_flags(
                path,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        }
        .context("load cuBLAS and its companion DLLs")?;
        let create = unsafe {
            *library.get::<unsafe extern "system" fn(*mut Handle) -> i32>(b"cublasCreate_v2\0")?
        };
        let destroy = unsafe { *library.get(b"cublasDestroy_v2\0")? };
        let gemm = unsafe { *library.get::<Gemm>(b"cublasGemmEx\0")? };
        let mut handle = null_mut();
        let status = unsafe { create(&mut handle) };
        ensure!(
            status == 0,
            "create cuBLAS handle failed with status {status}"
        );
        Ok(Some(Self {
            handle,
            destroy,
            gemm,
            _library: library,
        }))
    }

    pub(super) fn project(
        &self,
        weights: DevicePtr,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        columns: u32,
        tokens: usize,
    ) -> Result<()> {
        let rows = rows as i32;
        let columns = columns as i32;
        let (alpha, beta) = (1.0f32, 0.0f32);
        // Each row-major token vector is a cuBLAS column. Input columns
        // contain the BF16 high terms followed by the residual terms.
        let status = unsafe {
            (self.gemm)(
                self.handle,
                OP_T,
                OP_N,
                rows,
                (tokens * 2) as i32,
                columns,
                (&raw const alpha).cast(),
                weights as *const c_void,
                BF16,
                columns,
                input as *const c_void,
                BF16,
                columns,
                (&raw const beta).cast(),
                output as *mut c_void,
                F32,
                rows,
                COMPUTE_F32,
                DEFAULT_GEMM,
            )
        };
        ensure!(
            status == 0,
            "launch BF16 cuBLAS GEMM failed with status {status}"
        );
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.handle) };
    }
}
