//! Safe Rust bindings over Epzero's stable C11 ABI (`epzero_c.h`).

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_char, c_double, c_float, c_int};
use std::ptr;

#[repr(C)]
pub struct EpzeroIndex {
    _private: [u8; 0],
}

#[repr(C)]
pub struct EpzeroStore {
    _private: [u8; 0],
}

extern "C" {
    fn epzero_last_error() -> *const c_char;
    fn epzero_version() -> *const c_char;
    fn epzero_c_api_version() -> u32;
    fn epzero_string_free(s: *mut c_char);

    fn epzero_index_create(
        dim: u32,
        metric: c_int,
        max_elements: usize,
        m: u32,
        ef_construction: u32,
    ) -> *mut EpzeroIndex;
    fn epzero_index_load(path: *const c_char) -> *mut EpzeroIndex;
    fn epzero_index_save(idx: *mut EpzeroIndex, path: *const c_char) -> c_int;
    fn epzero_index_add(idx: *mut EpzeroIndex, label: u64, vector: *const c_float, dim: u32) -> c_int;
    fn epzero_index_remove(idx: *mut EpzeroIndex, label: u64) -> c_int;
    fn epzero_index_search(
        idx: *mut EpzeroIndex,
        query: *const c_float,
        dim: u32,
        k: usize,
        ef: u32,
        out_labels: *mut u64,
        out_distances: *mut c_float,
        out_count: *mut usize,
    ) -> c_int;
    fn epzero_index_size(idx: *mut EpzeroIndex) -> usize;
    fn epzero_index_in_degree_stats_json(idx: *mut EpzeroIndex) -> *mut c_char;
    fn epzero_index_repair_tail(
        idx: *mut EpzeroIndex,
        budget: usize,
        ef: u32,
        out_repaired: *mut usize,
    ) -> c_int;
    fn epzero_index_free(idx: *mut EpzeroIndex);

    fn epzero_store_open(
        dir: *const c_char,
        dim: u32,
        metric: c_int,
        max_elements: usize,
        m: u32,
        ef_construction: u32,
        sync_mode: c_int,
        enable_text: c_int,
    ) -> *mut EpzeroStore;
    fn epzero_store_upsert(
        store: *mut EpzeroStore,
        label: u64,
        vector: *const c_float,
        dim: u32,
        text_utf8: *const c_char,
        metadata_json_utf8: *const c_char,
    ) -> c_int;
    fn epzero_store_upsert_batch(
        store: *mut EpzeroStore,
        count: usize,
        labels: *const u64,
        vectors: *const c_float,
        dim: u32,
        texts_utf8: *const *const c_char,
        metadatas_json_utf8: *const *const c_char,
    ) -> c_int;
    fn epzero_store_remove(store: *mut EpzeroStore, label: u64) -> c_int;
    fn epzero_store_search_dense(
        store: *mut EpzeroStore,
        query: *const c_float,
        dim: u32,
        k: usize,
        ef: u32,
        out_labels: *mut u64,
        out_scores: *mut c_float,
        out_count: *mut usize,
    ) -> c_int;
    fn epzero_store_search_hybrid(
        store: *mut EpzeroStore,
        query: *const c_float,
        dim: u32,
        query_text_utf8: *const c_char,
        k: usize,
        ef: u32,
        vec_weight: c_double,
        text_weight: c_double,
        rrf_k: c_double,
        out_labels: *mut u64,
        out_scores: *mut c_float,
        out_count: *mut usize,
    ) -> c_int;
    fn epzero_store_get_metadata_json(store: *mut EpzeroStore, label: u64) -> *mut c_char;
    fn epzero_store_count(store: *mut EpzeroStore) -> usize;
    fn epzero_store_flush(store: *mut EpzeroStore) -> c_int;
    fn epzero_store_compact(store: *mut EpzeroStore) -> c_int;
    fn epzero_store_health_json(store: *mut EpzeroStore) -> *mut c_char;
    fn epzero_store_close(store: *mut EpzeroStore);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Metric {
    L2 = 0,
    InnerProduct = 1,
    Cosine = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SyncMode {
    Always = 0,
    Batch = 1,
    None = 2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub label: u64,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct EpzeroError {
    pub code: i32,
    pub message: String,
}

impl fmt::Display for EpzeroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "epzero error ({}): {}", self.code, self.message)
    }
}

impl std::error::Error for EpzeroError {}

fn last_error(code: i32) -> EpzeroError {
    let msg = unsafe {
        let ptr = epzero_last_error();
        if ptr.is_null() {
            "unknown error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    EpzeroError { code, message: msg }
}

unsafe fn take_owned_string(ptr: *mut c_char) -> Result<String, EpzeroError> {
    if ptr.is_null() {
        return Err(last_error(-5));
    }
    let out = CStr::from_ptr(ptr).to_string_lossy().into_owned();
    epzero_string_free(ptr);
    Ok(out)
}

pub fn version() -> String {
    unsafe { CStr::from_ptr(epzero_version()).to_string_lossy().into_owned() }
}

pub fn c_api_version() -> u32 {
    unsafe { epzero_c_api_version() }
}

pub struct Index {
    ptr: *mut EpzeroIndex,
}

// HnswIndex supports concurrent reads (shared_lock) and synchronized writes.
unsafe impl Send for Index {}
unsafe impl Sync for Index {}

impl Index {
    pub fn create(
        dim: u32,
        metric: Metric,
        max_elements: usize,
        m: u32,
        ef_construction: u32,
    ) -> Result<Self, EpzeroError> {
        let ptr = unsafe { epzero_index_create(dim, metric as c_int, max_elements, m, ef_construction) };
        if ptr.is_null() {
            return Err(last_error(-5));
        }
        Ok(Self { ptr })
    }

    pub fn load(path: &str) -> Result<Self, EpzeroError> {
        let c_path = CString::new(path).map_err(|_| EpzeroError {
            code: -1,
            message: "path contains interior NUL".into(),
        })?;
        let ptr = unsafe { epzero_index_load(c_path.as_ptr()) };
        if ptr.is_null() {
            return Err(last_error(-4));
        }
        Ok(Self { ptr })
    }

    pub fn save(&self, path: &str) -> Result<(), EpzeroError> {
        let c_path = CString::new(path).map_err(|_| EpzeroError {
            code: -1,
            message: "path contains interior NUL".into(),
        })?;
        let rc = unsafe { epzero_index_save(self.ptr, c_path.as_ptr()) };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn add(&mut self, label: u64, vector: &[f32]) -> Result<(), EpzeroError> {
        let rc = unsafe { epzero_index_add(self.ptr, label, vector.as_ptr(), vector.len() as u32) };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn remove(&mut self, label: u64) -> Result<(), EpzeroError> {
        let rc = unsafe { epzero_index_remove(self.ptr, label) };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn search(&self, query: &[f32], k: usize, ef: u32) -> Result<Vec<Hit>, EpzeroError> {
        let mut labels = vec![0u64; k];
        let mut dists = vec![0.0f32; k];
        let mut count = 0usize;
        let rc = unsafe {
            epzero_index_search(
                self.ptr,
                query.as_ptr(),
                query.len() as u32,
                k,
                ef,
                labels.as_mut_ptr(),
                dists.as_mut_ptr(),
                &mut count,
            )
        };
        if rc != 0 {
            return Err(last_error(rc));
        }
        Ok((0..count)
            .map(|i| Hit { label: labels[i], score: dists[i] })
            .collect())
    }

    pub fn len(&self) -> usize {
        unsafe { epzero_index_size(self.ptr) }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn in_degree_stats_json(&self) -> Result<String, EpzeroError> {
        unsafe { take_owned_string(epzero_index_in_degree_stats_json(self.ptr)) }
    }

    pub fn repair_tail(&mut self, budget: usize, ef: u32) -> Result<usize, EpzeroError> {
        let mut repaired = 0usize;
        let rc = unsafe { epzero_index_repair_tail(self.ptr, budget, ef, &mut repaired) };
        if rc != 0 { Err(last_error(rc)) } else { Ok(repaired) }
    }
}

impl Drop for Index {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { epzero_index_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct Store {
    ptr: *mut EpzeroStore,
}

// epzero_store_t synchronizes all writers (write_mu/batch_mu) and text/doc access (doc_mu).
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

impl Store {
    pub fn open(
        dir: &str,
        dim: u32,
        metric: Metric,
        max_elements: usize,
        m: u32,
        ef_construction: u32,
        sync_mode: SyncMode,
        enable_text: bool,
    ) -> Result<Self, EpzeroError> {
        let c_dir = CString::new(dir).map_err(|_| EpzeroError {
            code: -1,
            message: "dir contains interior NUL".into(),
        })?;
        let ptr = unsafe {
            epzero_store_open(
                c_dir.as_ptr(),
                dim,
                metric as c_int,
                max_elements,
                m,
                ef_construction,
                sync_mode as c_int,
                if enable_text { 1 } else { 0 },
            )
        };
        if ptr.is_null() {
            return Err(last_error(-4));
        }
        Ok(Self { ptr })
    }

    pub fn upsert(
        &mut self,
        label: u64,
        vector: &[f32],
        text: Option<&str>,
        metadata_json: Option<&str>,
    ) -> Result<(), EpzeroError> {
        let c_text = text.map(CString::new).transpose().map_err(|_| EpzeroError {
            code: -1,
            message: "text contains interior NUL".into(),
        })?;
        let c_meta = metadata_json.map(CString::new).transpose().map_err(|_| EpzeroError {
            code: -1,
            message: "metadata contains interior NUL".into(),
        })?;
        let rc = unsafe {
            epzero_store_upsert(
                self.ptr,
                label,
                vector.as_ptr(),
                vector.len() as u32,
                c_text.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                c_meta.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            )
        };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn upsert_batch(
        &mut self,
        labels: &[u64],
        vectors: &[f32],
        dim: u32,
        texts: Option<&[Option<&str>]>,
        metadatas_json: Option<&[Option<&str>]>,
    ) -> Result<(), EpzeroError> {
        let count = labels.len();
        if count == 0 && vectors.is_empty()
            && texts.map_or(true, |rows| rows.is_empty())
            && metadatas_json.map_or(true, |rows| rows.is_empty())
        {
            return Ok(());
        }
        if count == 0 || dim == 0 || count.checked_mul(dim as usize) != Some(vectors.len()) {
            return Err(EpzeroError {
                code: -1,
                message: "vectors slice length must equal labels.len() * dim".into(),
            });
        }
        let mut owned_texts: Vec<Option<CString>> = Vec::new();
        let mut text_ptrs: Vec<*const c_char> = Vec::new();
        let texts_ptr = if let Some(ts) = texts {
            if ts.len() != count {
                return Err(EpzeroError { code: -1, message: "texts length must equal labels.len()".into() });
            }
            owned_texts.reserve(count);
            text_ptrs.reserve(count);
            for t in ts {
                match t {
                    Some(s) => {
                        let cs = CString::new(*s).map_err(|_| EpzeroError {
                            code: -1,
                            message: "text contains interior NUL".into(),
                        })?;
                        text_ptrs.push(cs.as_ptr());
                        owned_texts.push(Some(cs));
                    }
                    None => {
                        text_ptrs.push(ptr::null());
                        owned_texts.push(None);
                    }
                }
            }
            text_ptrs.as_ptr()
        } else {
            ptr::null()
        };

        let mut owned_metas: Vec<Option<CString>> = Vec::new();
        let mut meta_ptrs: Vec<*const c_char> = Vec::new();
        let metas_ptr = if let Some(ms) = metadatas_json {
            if ms.len() != count {
                return Err(EpzeroError { code: -1, message: "metadatas_json length must equal labels.len()".into() });
            }
            owned_metas.reserve(count);
            meta_ptrs.reserve(count);
            for m in ms {
                match m {
                    Some(s) => {
                        let cs = CString::new(*s).map_err(|_| EpzeroError {
                            code: -1,
                            message: "metadata contains interior NUL".into(),
                        })?;
                        meta_ptrs.push(cs.as_ptr());
                        owned_metas.push(Some(cs));
                    }
                    None => {
                        meta_ptrs.push(ptr::null());
                        owned_metas.push(None);
                    }
                }
            }
            meta_ptrs.as_ptr()
        } else {
            ptr::null()
        };

        let rc = unsafe {
            epzero_store_upsert_batch(
                self.ptr,
                count,
                labels.as_ptr(),
                vectors.as_ptr(),
                dim,
                texts_ptr,
                metas_ptr,
            )
        };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn remove(&mut self, label: u64) -> Result<(), EpzeroError> {
        let rc = unsafe { epzero_store_remove(self.ptr, label) };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn search_dense(&self, query: &[f32], k: usize, ef: u32) -> Result<Vec<Hit>, EpzeroError> {
        let mut labels = vec![0u64; k];
        let mut scores = vec![0.0f32; k];
        let mut count = 0usize;
        let rc = unsafe {
            epzero_store_search_dense(
                self.ptr,
                query.as_ptr(),
                query.len() as u32,
                k,
                ef,
                labels.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut count,
            )
        };
        if rc != 0 {
            return Err(last_error(rc));
        }
        Ok((0..count)
            .map(|i| Hit { label: labels[i], score: scores[i] })
            .collect())
    }

    pub fn search_hybrid(
        &self,
        query: Option<&[f32]>,
        query_text: Option<&str>,
        k: usize,
        ef: u32,
        vec_weight: f64,
        text_weight: f64,
        rrf_k: f64,
    ) -> Result<Vec<Hit>, EpzeroError> {
        let c_text = query_text.map(CString::new).transpose().map_err(|_| EpzeroError {
            code: -1,
            message: "query_text contains interior NUL".into(),
        })?;
        let mut labels = vec![0u64; k];
        let mut scores = vec![0.0f32; k];
        let mut count = 0usize;
        let (q_ptr, q_dim) = match query {
            Some(v) => (v.as_ptr(), v.len() as u32),
            None => (ptr::null(), 0),
        };
        let rc = unsafe {
            epzero_store_search_hybrid(
                self.ptr,
                q_ptr,
                q_dim,
                c_text.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                k,
                ef,
                vec_weight,
                text_weight,
                rrf_k,
                labels.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut count,
            )
        };
        if rc != 0 {
            return Err(last_error(rc));
        }
        Ok((0..count)
            .map(|i| Hit { label: labels[i], score: scores[i] })
            .collect())
    }

    pub fn metadata_json(&self, label: u64) -> Result<String, EpzeroError> {
        unsafe { take_owned_string(epzero_store_get_metadata_json(self.ptr, label)) }
    }

    pub fn len(&self) -> usize {
        unsafe { epzero_store_count(self.ptr) }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn flush(&mut self) -> Result<(), EpzeroError> {
        let rc = unsafe { epzero_store_flush(self.ptr) };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn compact(&mut self) -> Result<(), EpzeroError> {
        let rc = unsafe { epzero_store_compact(self.ptr) };
        if rc != 0 { Err(last_error(rc)) } else { Ok(()) }
    }

    pub fn health_json(&self) -> Result<String, EpzeroError> {
        unsafe { take_owned_string(epzero_store_health_json(self.ptr)) }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { epzero_store_close(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_hybrid_store() {
        assert_eq!(c_api_version(), 1);
        assert!(!version().is_empty());

        let dir = std::env::temp_dir().join(format!("epzero_rs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_str = dir.to_str().unwrap();

        {
            let mut store = Store::open(dir_str, 4, Metric::Cosine, 64, 16, 100, SyncMode::Always, true).unwrap();
            store
                .upsert(1, &[1.0, 0.0, 0.0, 0.0], Some("error ERR_RUST_42"), Some(r#"{"lang":"rust"}"#))
                .unwrap();
            store
                .upsert(2, &[0.95, 0.3, 0.0, 0.0], Some("overview doc"), Some(r#"{"lang":"en"}"#))
                .unwrap();
            store.flush().unwrap();

            let hits = store
                .search_hybrid(Some(&[0.95, 0.3, 0.0, 0.0]), Some("ERR_RUST_42"), 2, 32, 1.0, 2.0, 60.0)
                .unwrap();
            assert_eq!(hits[0].label, 1);
            assert_eq!(store.metadata_json(1).unwrap(), r#"{"lang":"rust"}"#);

            store
                .upsert_batch(
                    &[3, 4],
                    &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    4,
                    Some(&[Some("batch doc three"), Some("batch doc four")]),
                    Some(&[Some(r#"{"batch":true}"#), None]),
                )
                .unwrap();
            assert_eq!(store.len(), 4);
            assert_eq!(store.metadata_json(3).unwrap(), r#"{"batch":true}"#);
            assert!(store.upsert_batch(&[], &[1.0], 4, None, None).is_err());
            assert!(store.upsert_batch(&[], &[], 4, Some(&[Some("extra")]), None).is_err());
            assert!(store.upsert_batch(&[1], &[], 0, None, None).is_err());
            assert_eq!(store.len(), 4);
            store.upsert_batch(&[1 << 40], &[0., 0., 0., 1.], 4,
                Some(&[Some("京都")]), Some(&[Some(r#"{"city":"京都"}"#)])).unwrap();
            store.flush().unwrap();
        }
        {
            let store = std::sync::Arc::new(
                Store::open(dir_str, 4, Metric::Cosine, 64, 16, 100, SyncMode::Always, true).unwrap(),
            );
            assert_eq!(store.len(), 5);
            assert_eq!(store.metadata_json(1 << 40).unwrap(), r#"{"city":"京都"}"#);
            let mut handles = Vec::new();
            for _ in 0..4 {
                let s = std::sync::Arc::clone(&store);
                handles.push(std::thread::spawn(move || {
                    let hits = s
                        .search_hybrid(Some(&[1.0, 0.0, 0.0, 0.0]), Some("ERR_RUST_42"), 2, 32, 1.0, 2.0, 60.0)
                        .unwrap();
                    assert_eq!(hits[0].label, 1);
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
