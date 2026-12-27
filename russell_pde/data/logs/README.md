# Historical Brusselator PDE logs

These files are historical run outputs captured while the Brusselator PDE CLI lived in `russell_ode` as `--bin brusselator_pde`.
The program now lives in `russell_pde` as `examples/brusselator_pde.rs`; run it from `russell_pde` with:

```bash
cargo run --release --features intel_mkl,umfpack,mumps --example brusselator_pde -- --npoint=513
```

The command lines recorded inside the logs still show the old `--bin` invocation and older flags; treat them as historical artifacts.
