# Third-party notices

These files are copied unmodified from the [`moravec`](https://www.npmjs.com/package/moravec) npm package, version `0.4.0`, published under the [Apache License 2.0](../../LICENSE). The CLI ships them so that `moravec controller build` can compile controllers; they are vendored here so the starter builds without the CLI.

| File in this repository | Path in the package | SHA-256 |
| --- | --- | --- |
| `third_party/moravec/include/moravec_controller.h` | `dist/assets/controllers/include/moravec_controller.h` | `94cc628bc03248133fb9fecb166a44d4e8316c0011bde124a1278b3954957f0f` |
| `third_party/moravec/include/moravec_params.hpp` | `dist/assets/controllers/include/moravec_params.hpp` | `9262d4530b07d65edcb1f0b8e7bd653a0a1741d257e7edfb7b7ea011433a7e9d` |
| `schemas/controller-manifest.schema.json` | `dist/assets/controller-manifest.schema.json` | `27b115d44a75e31f3f42fac36a103d566a9b62209d1d9ee3dabdfee9fa4cc5de` |

`moravec controller build` passes `-DMORAVEC_CONTROLLER_INCLUDE_DIR` pointing at the headers bundled with the installed CLI, which take precedence over these copies. When you upgrade the CLI, refresh the copies from its package if the ABI version (`MV_ABI_VERSION`) changes.

The example controller, tests and scripts are original to this repository.
