// Offline CPython stable-ABI bridge. Every entrant holds the GIL. Keep one
// stack of scoped references per thread so nested calls and hooks can safely
// outlive their installing frame via Python's ordinary reference ownership.
#define Py_LIMITED_API 0x030a0000
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <malloc.h>

typedef struct Frame {
    PyObject **refs, *type, *value, *trace;
    size_t count, size;
} Frame;
static _Thread_local Frame *current;
#define P(x) ((PyObject *)(uintptr_t)(x))
#define H(x) ((uint64_t)(uintptr_t)(x))

static uint64_t hold(PyObject *p) {
    Frame *f = current;
    if (p && f->count == f->size) {
        size_t n = f->size ? f->size * 2 : 64;
        PyObject **refs = PyMem_Realloc(f->refs, n * sizeof(*refs));
        if (refs) {
            f->refs = refs;
            f->size = n;
        } else {
            Py_DECREF(p);
            p = PyErr_NoMemory();
        }
    }
    if (!p) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "observer received no result");
        if (f->type) PyErr_Clear();
        else PyErr_Fetch(&f->type, &f->value, &f->trace);
        return 0;
    }
    f->refs[f->count++] = p;
    return H(p);
}

uint64_t lf_mark(void) { return current->count; }
void lf_pop(uint64_t n) {
    while (current->count > n) Py_DECREF(current->refs[--current->count]);
}
uint64_t lf_none(void) { return H(Py_None); }
uint64_t lf_bool(int b) { return H(b ? Py_True : Py_False); }
uint64_t lf_text(const char *text, int n) { return hold(PyUnicode_FromStringAndSize(text,n)); }
uint64_t lf_int(int64_t n) { return hold(PyLong_FromLongLong(n)); }
uint64_t lf_double(double n) { return hold(PyFloat_FromDouble(n)); }
uint64_t lf_import(const char *name) { return hold(PyImport_ImportModule(name)); }
uint64_t lf_attr(uint64_t obj, const char *name) { return hold(PyObject_GetAttrString(P(obj), name)); }
uint64_t lf_get(uint64_t obj, uint64_t key) { return hold(PyObject_GetItem(P(obj),P(key))); }
uint64_t lf_set(uint64_t obj, uint64_t key, uint64_t value) {
    return PyObject_SetItem(P(obj),P(key),P(value)) ? hold(NULL) : H(Py_None);
}
uint64_t lf_truth(uint64_t obj) {
    int result = PyObject_IsTrue(P(obj));
    return result < 0 ? hold(NULL) : lf_bool(result);
}
uint64_t lf_number(uint64_t obj, int64_t *out) {
    *out = PyLong_AsLongLong(P(obj));
    return PyErr_Occurred() ? hold(NULL) : H(Py_None);
}
uint64_t lf_error_obj(int kind, uint64_t msg) {
    PyErr_SetObject(kind == 1 ? PyExc_ValueError : PyExc_EOFError, P(msg));
    return hold(NULL);
}
uint64_t lf_error(const char *msg) {
    PyErr_SetString(PyExc_RuntimeError, msg);
    return hold(NULL);
}
uint64_t lf_invoke(uint64_t fn, uint64_t *args, int n, uint64_t kwargs) {
    PyObject *tuple = PyTuple_New(n);
    if (!tuple) return hold(NULL);
    for (int i=0; i<n; ++i) {
        if (PyTuple_SetItem(tuple, i, Py_NewRef(P(args[i]))) < 0) {
            Py_DECREF(tuple);
            return hold(NULL);
        }
    }
    PyObject *result = PyObject_Call(P(fn), tuple, P(kwargs));
    Py_DECREF(tuple);
    return hold(result);
}
void lf_trim(void) { (void)malloc_trim(0); }
uint64_t lf_mallinfo(void) {
    struct mallinfo2 m = mallinfo2();
    return hold(Py_BuildValue("{s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K,s:K}",
        "arena",(unsigned long long)m.arena,"ordblks",(unsigned long long)m.ordblks,
        "smblks",(unsigned long long)m.smblks,"hblks",(unsigned long long)m.hblks,
        "hblkhd",(unsigned long long)m.hblkhd,"usmblks",(unsigned long long)m.usmblks,
        "fsmblks",(unsigned long long)m.fsmblks,"uordblks",(unsigned long long)m.uordblks,
        "fordblks",(unsigned long long)m.fordblks,"keepcost",(unsigned long long)m.keepcost));
}

extern void moonbit_init(void);
extern uint64_t lf_dispatch(int, uint64_t, uint64_t, uint64_t);
static PyObject *dispatch(int op, PyObject *module, PyObject *args, PyObject *kwargs) {
    Frame frame = {0}, *previous = current;
    current = &frame;
    PyObject *result = P(lf_dispatch(op, H(module), H(args), H(kwargs)));
    if (result && !frame.type) Py_INCREF(result);
    lf_pop(0);
    PyMem_Free(frame.refs);
    current = previous;
    if (frame.type) {
        PyErr_Restore(frame.type, frame.value, frame.trace);
        return NULL;
    }
    if (!result) PyErr_SetString(PyExc_RuntimeError, "invalid observer operation");
    return result;
}

#define OBSERVERS(X) X(history,0) X(phase,1) X(release,2) X(profile,3) X(watch,4) \
    X(before,5) X(after,6) X(loader,7) X(track,8) X(resume,9) X(complete,10) \
    X(reader,11) X(parts,12) X(tensor,13) X(returned,14) X(vllm_work,15) X(sglang_work,16) X(check_reader,17)
#define ENTRY(name,id) static PyObject *obs_##name(PyObject *mod, PyObject *args, PyObject *kw) { \
    return dispatch(id, mod, args, kw); }
OBSERVERS(ENTRY)
#define METHOD(name,id) {#name, (PyCFunction)(void(*)(void))obs_##name, METH_VARARGS | METH_KEYWORDS, NULL},
static PyMethodDef methods[] = { OBSERVERS(METHOD) {NULL, NULL, 0, NULL} };
static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_lunaflux_observer", NULL, -1, methods, NULL, NULL, NULL, NULL
};
PyMODINIT_FUNC PyInit__lunaflux_observer(void) {
    moonbit_init();
    return PyModule_Create(&definition);
}
