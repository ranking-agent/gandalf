//! Optional compiled kernels for gandalf's response building.
//!
//! `gandalf.search.lookup._single_path_json` calls these when the module is
//! importable and falls back to its own Python otherwise, so the output of
//! each function here must be exactly what that Python builds:
//! `tests/test_native.py` and the byte-identity suites check that.

use numpy::prelude::*;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

/// Each distinct edge's knowledge-graph Edge dict, as `_minimal_edge`
/// (`full == false`) or `_full_edge` (`full == true`) builds it, key order
/// included.
///
/// Arrays are parallel, one entry per edge: its forward-CSR position, the
/// predicate id it was matched with, its stored subject and object node
/// indices, and its qualifiers / sources / (knowledge_level, agent_type)
/// pool codes.  An edge already in `cache` is taken from it; every edge
/// built is added to it.  In a full response an edge listed in `urls`
/// (it has `source_record_urls`) is left as None for the caller.
#[pyfunction]
#[pyo3(signature = (
    fwd, pred_ids, subj_idx, obj_idx, qual_codes, src_codes, klat_codes,
    predicates, node_ids, quals_pool, sources_pool, kl_at_pool,
    cache, full, details, urls,
))]
#[allow(clippy::too_many_arguments)]
fn build_edges<'py>(
    py: Python<'py>,
    fwd: PyReadonlyArray1<'py, i64>,
    pred_ids: PyReadonlyArray1<'py, i64>,
    subj_idx: PyReadonlyArray1<'py, i64>,
    obj_idx: PyReadonlyArray1<'py, i64>,
    qual_codes: PyReadonlyArray1<'py, i64>,
    src_codes: PyReadonlyArray1<'py, i64>,
    klat_codes: PyReadonlyArray1<'py, i64>,
    predicates: &Bound<'py, PyAny>,
    node_ids: &Bound<'py, PyDict>,
    quals_pool: &Bound<'py, PyList>,
    sources_pool: &Bound<'py, PyList>,
    kl_at_pool: &Bound<'py, PyList>,
    cache: &Bound<'py, PyDict>,
    full: bool,
    details: &Bound<'py, PyDict>,
    urls: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyList>> {
    let fwd = fwd.as_slice()?;
    let pred_ids = pred_ids.as_slice()?;
    let subj_idx = subj_idx.as_slice()?;
    let obj_idx = obj_idx.as_slice()?;
    let qual_codes = qual_codes.as_slice()?;
    let src_codes = src_codes.as_slice()?;
    let klat_codes = klat_codes.as_slice()?;
    let n = fwd.len();
    for len in [
        pred_ids.len(),
        subj_idx.len(),
        obj_idx.len(),
        qual_codes.len(),
        src_codes.len(),
        klat_codes.len(),
    ] {
        if len != n {
            return Err(PyValueError::new_err("edge arrays must be parallel"));
        }
    }

    // Interned keys: one PyString each for the whole batch.
    let k_sources = pyo3::intern!(py, "sources");
    let k_qualifiers = pyo3::intern!(py, "qualifiers");
    let k_knowledge_level = pyo3::intern!(py, "knowledge_level");
    let k_agent_type = pyo3::intern!(py, "agent_type");
    let k_predicate = pyo3::intern!(py, "predicate");
    let k_attributes = pyo3::intern!(py, "attributes");
    let k_subject = pyo3::intern!(py, "subject");
    let k_object = pyo3::intern!(py, "object");

    let out = PyList::empty(py);
    for i in 0..n {
        let key = fwd[i];
        if let Some(edge) = cache.get_item(key)? {
            out.append(edge)?;
            continue;
        }
        if full && urls.contains(key)? {
            out.append(py.None())?;
            continue;
        }
        let predicate = predicates.get_item(pred_ids[i])?;
        let subject = node_ids
            .get_item(subj_idx[i])?
            .ok_or_else(|| PyValueError::new_err("subject node has no id"))?;
        let object = node_ids
            .get_item(obj_idx[i])?
            .ok_or_else(|| PyValueError::new_err("object node has no id"))?;
        let qualifiers = quals_pool.get_item(qual_codes[i] as usize)?;
        let kl_at = kl_at_pool.get_item(klat_codes[i] as usize)?;
        let kl_at = kl_at.cast::<PyTuple>()?;
        let knowledge_level = kl_at.get_item(0)?;
        let agent_type = kl_at.get_item(1)?;

        let edge = PyDict::new(py);
        if full {
            // _full_edge: the traversal props, then knowledge_level /
            // agent_type and predicate, the cold-path detail, the ends,
            // and finally an empty qualifiers list pruned.
            edge.set_item(k_sources, sources_pool.get_item(src_codes[i] as usize)?)?;
            edge.set_item(k_qualifiers, &qualifiers)?;
            edge.set_item(k_knowledge_level, knowledge_level)?;
            edge.set_item(k_agent_type, agent_type)?;
            edge.set_item(k_predicate, predicate)?;
            if let Some(detail) = details.get_item(key)? {
                if detail.is_instance_of::<PyBytes>() {
                    edge.set_item(k_attributes, detail)?;
                } else {
                    edge.update(detail.cast::<PyDict>()?.as_mapping())?;
                }
            }
            edge.set_item(k_subject, subject)?;
            edge.set_item(k_object, object)?;
            if !qualifiers.is_truthy()? {
                edge.del_item(k_qualifiers)?;
            }
        } else {
            // _minimal_edge
            edge.set_item(k_predicate, predicate)?;
            edge.set_item(k_subject, subject)?;
            edge.set_item(k_object, object)?;
            edge.set_item(k_knowledge_level, knowledge_level)?;
            edge.set_item(k_agent_type, agent_type)?;
            if qualifiers.is_truthy()? {
                edge.set_item(k_qualifiers, qualifiers)?;
            }
        }
        cache.set_item(key, &edge)?;
        out.append(edge)?;
    }
    Ok(out)
}

/// The JSON of a run of results, written from the template's literal pieces
/// and IDs copied out of the memory-mapped ID stores.
///
/// Result `i` is `literals[0]`, then for each of its `k` node columns the ID
/// of node `node_matrix[i, c]` followed by the next literal, then for each
/// of its `m` edge bindings the IDs of edges
/// `slot_edges[slot_starts[i*m + j] .. slot_starts[i*m + j + 1]]` joined by
/// commas, followed by the next literal.  An ID is the JSON span
/// `blob[offsets[x] .. offsets[x + 1]]` of its store, each blob a uint8
/// array (a zero-copy view of the store's memory map).  The last literal ends
/// a result with a comma, as `_single_path_json`'s template does.
///
/// Returns one bytes object per non-empty run `[bounds[r], bounds[r+1])`,
/// without the trailing comma of its last result.
#[pyfunction]
#[pyo3(signature = (
    literals, node_blob, node_offsets, node_matrix,
    edge_blob, edge_offsets, slot_edges, slot_starts, bounds,
))]
#[allow(clippy::too_many_arguments)]
fn write_results<'py>(
    py: Python<'py>,
    literals: Vec<Vec<u8>>,
    node_blob: PyReadonlyArray1<'py, u8>,
    node_offsets: PyReadonlyArray1<'py, i64>,
    node_matrix: PyReadonlyArray2<'py, i64>,
    edge_blob: PyReadonlyArray1<'py, u8>,
    edge_offsets: PyReadonlyArray1<'py, i64>,
    slot_edges: PyReadonlyArray1<'py, i64>,
    slot_starts: PyReadonlyArray1<'py, i64>,
    bounds: Vec<usize>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let node_bytes = node_blob.as_slice()?;
    let edge_bytes = edge_blob.as_slice()?;
    let node_offsets = node_offsets.as_slice()?;
    let edge_offsets = edge_offsets.as_slice()?;
    let slot_edges = slot_edges.as_slice()?;
    let slot_starts = slot_starts.as_slice()?;
    let shape = node_matrix.shape();
    let (n, k) = (shape[0], shape[1]);
    let nodes = node_matrix.as_slice()?;
    if literals.is_empty() || literals.len() < k + 1 {
        return Err(PyValueError::new_err("too few template literals"));
    }
    let m = literals.len() - 1 - k;
    if slot_starts.len() != n * m + 1 {
        return Err(PyValueError::new_err(
            "slot_starts must have n*m + 1 entries",
        ));
    }

    let span = |bytes: &'_ [u8], offsets: &[i64], x: i64| -> PyResult<(usize, usize)> {
        let x = usize::try_from(x).map_err(|_| PyValueError::new_err("negative id index"))?;
        if x + 1 >= offsets.len() {
            return Err(PyValueError::new_err("id index out of range"));
        }
        let (a, b) = (offsets[x] as usize, offsets[x + 1] as usize);
        if a > b || b > bytes.len() {
            return Err(PyValueError::new_err("corrupt id offsets"));
        }
        Ok((a, b))
    };

    let mut out = Vec::new();
    for w in bounds.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b <= a {
            continue;
        }
        if b > n {
            return Err(PyValueError::new_err("bound beyond the results"));
        }
        let mut buf: Vec<u8> = Vec::with_capacity((b - a) * 256);
        for i in a..b {
            buf.extend_from_slice(&literals[0]);
            for c in 0..k {
                let (s, e) = span(node_bytes, node_offsets, nodes[i * k + c])?;
                buf.extend_from_slice(&node_bytes[s..e]);
                buf.extend_from_slice(&literals[c + 1]);
            }
            for j in 0..m {
                let slot = i * m + j;
                let (lo, hi) = (slot_starts[slot] as usize, slot_starts[slot + 1] as usize);
                for (t, &edge) in slot_edges[lo..hi].iter().enumerate() {
                    if t > 0 {
                        buf.push(b',');
                    }
                    let (s, e) = span(edge_bytes, edge_offsets, edge)?;
                    buf.extend_from_slice(&edge_bytes[s..e]);
                }
                buf.extend_from_slice(&literals[k + j + 1]);
            }
        }
        buf.pop(); // the last result's trailing comma
        out.push(PyBytes::new(py, &buf));
    }
    Ok(out)
}

#[pymodule]
fn gandalf_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_edges, m)?)?;
    m.add_function(wrap_pyfunction!(write_results, m)?)?;
    Ok(())
}
