/* Optional exact native-endian binary64 bins. No floating point arithmetic. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

static PyObject *bins(PyObject *self, PyObject *arg) {
    Py_buffer v;
    int64_t hi[2048] = {0}, lo[2048] = {0};
    if (PyObject_GetBuffer(arg, &v, PyBUF_CONTIG_RO | PyBUF_FORMAT) < 0)
        return NULL;
    if (v.itemsize != 8 || !v.format || strcmp(v.format, "d") != 0 ||
        !PyBuffer_IsContiguous(&v, 'C') || v.len < 0 || v.len > (8 << 18) ||
        v.len % 8 != 0) {
        PyBuffer_Release(&v);
        return PyErr_Format(PyExc_ValueError, "expected native contiguous binary64 block");
    }
    for (Py_ssize_t i = 0; i < v.len; i += 8) {
        uint64_t w;
        memcpy(&w, (const char *)v.buf + i, 8);
        unsigned e = (unsigned)((w >> 52) & 2047);
        if (e == 2047) {
            PyBuffer_Release(&v);
            return PyErr_Format(PyExc_ValueError, "nonfinite objective");
        }
        uint64_t hidden = UINT64_C(1) << 52;
        uint64_t mant = (w & (hidden - 1)) | (e ? hidden : 0);
        int64_t sign = (w >> 63) ? -1 : 1;
        /* At most 2^18 terms of less than 2^27 per signed bin. */
        hi[e] += sign * (int64_t)(mant >> 27);
        lo[e] += sign * (int64_t)(mant & ((1u << 27) - 1));
    }
    PyBuffer_Release(&v);
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    for (int e = 0; e < 2047; ++e) {
        if (!hi[e] && !lo[e]) continue;
        PyObject *row = Py_BuildValue("(iLL)", e, (long long)hi[e], (long long)lo[e]);
        if (!row || PyList_Append(out, row) < 0) {
            Py_XDECREF(row);
            Py_DECREF(out);
            return NULL;
        }
        Py_DECREF(row);
    }
    return out;
}

/* Exact range of binary positions needed, including every nonzero. */
static PyObject *span(PyObject *self, PyObject *arg) {
    Py_buffer v;
    if (PyObject_GetBuffer(arg, &v, PyBUF_CONTIG_RO | PyBUF_FORMAT) < 0)
        return NULL;
    if (v.itemsize != 8 || !v.format || strcmp(v.format, "d") != 0 ||
        !PyBuffer_IsContiguous(&v, 'C') || v.len < 0 || v.len > (8 << 26) ||
        v.len % 8 != 0) {
        PyBuffer_Release(&v);
        return PyErr_Format(PyExc_ValueError, "invalid grid block");
    }
    int top = -2048, bottom = 2048;
    for (Py_ssize_t i = 0; i < v.len; i += 8) {
        uint64_t w;
        memcpy(&w, (const char *)v.buf + i, 8);
        if (!(w << 1)) continue;
        int e = (int)((w >> 52) & 2047) - 1023;
        if (e < -850 || e >= 900) {
            PyBuffer_Release(&v);
            Py_RETURN_NONE;
        }
        /* Set the hidden bit. Higher bits cannot change trailing zeros. */
        w |= UINT64_C(1) << 52;
#if defined(__GNUC__) || defined(__clang__)
        int z = __builtin_ctzll(w);
#else
        int z = 0;
        while (!(w & 1)) { w >>= 1; ++z; }
#endif
        int low = e - 52 + z;
        if (low < bottom) bottom = low;
        if (e > top) top = e;
    }
    PyBuffer_Release(&v);
    return Py_BuildValue("(ii)", top, bottom);
}

static PyMethodDef methods[] = {
    {"span", span, METH_O, NULL},
    {"bins", bins, METH_O, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_dense_bins", NULL, -1, methods};
PyMODINIT_FUNC PyInit__dense_bins(void) { return PyModule_Create(&mod); }
