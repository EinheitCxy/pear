# HEI module split implementation plan

Follow [the approved design](../specs/2026-12-16-hei-modules.md) in the existing HEI working tree with Python 3.11 and MuJoCo 3.5.0.

- [x] Extract ARI schemas, RGB operations and the shared model protocol. Check Student and scanner imports independently.
- [x] Separate scene construction, scenarios, inspection and assets from command modules. Check the dependency graph and resource locations.
- [x] Separate training, physics probes, robot kinematics and viewer helpers. Keep all existing CLI arguments and update README navigation.
- [x] Check 14 help screens and the standalone suction command, Ruff and all 17 HEI test files against the 164-test baseline.
