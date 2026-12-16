# Changelog

All notable changes to cfspopcon will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Changed

- **radas config**: `radas_config.yaml` is removed, and radas runs with its own default `config.yaml` (`radas` with no `-c`), which has the same 50 x 100 density and temperature grid, species and years. Its `ne_tau` values are `1e15`, `1e16`, `0.5e17`, `1e17` and `1e18` m^-3 s (given by radas in ms) where `radas_config.yaml` had only `0.5e17`, which `reference_ne_tau` in the SPARC_PRD example still selects. The package requirement is `radas ^1!2.0.3`, with `allow-prereleases` set. The regression references change only in `radas_version`.
- **CI**: the radas calculation runs on every CI run. Only the downloaded OpenADAS files (`radas_dir/data_files`) are cached, keyed on a hash of radas's default `config.yaml`; the radas output is never stored, and each test job regenerates it. The `force_radas_rebuild` workflow input is removed.
- **CI**: workflows run with read-only token permissions by default, a dependency-review job runs on pull requests, and a weekly scheduled run re-resolves dependencies within the `pyproject.toml` ranges before testing.
- **Type checking**: `ty` 1.x replaces `mypy` as a blocking pre-commit and CI check. ruff now also enforces a complexity limit (`C901`, `max-complexity = 15`).
- **Coverage floor**: enforced in CI only, from the percentage in `.github/coverage_floor` (passed as `--cov-fail-under`), rather than in `pyproject.toml`, and raised from 82% to 84%.
- **Python 3.15**: CI tests Python 3.12 through 3.15, and the classifiers declare that range.
- **Point JSON files**: values are still rounded to 6 significant figures (7 when 6 figures would drop the fractional part), then written with ordinary JSON numbers. `25.0000` is now `25.0`.
- `pint` is declared as `>=0.25.3,<0.27.0`.
- `magnitude`, `magnitude_in_units` and `dimensionless_magnitude` are typed with overloads (DataArray in, DataArray out), so they type-check without suppressions. Behaviour is unchanged.
- `handle_deprecated_arguments` raises a `TypeError` (previously an `AttributeError`) when deprecated profile-form inputs are combined with a plain `Algorithm`.

### Fixed

- Giving a value or a `read_case` override for a variable which the case also scans over in `grid` raises an error. The value was silently ignored.
- `interp_to` in a point works for variables starting with any of the letters in `dim_`, such as `major_radius`, which raised a `KeyError`.
- A number for `impurity_concentration` or `intrinsic_impurity_concentration` raises an error asking for a value for each species.
- Integer values are accepted for `ne_tau` and for impurity concentrations, and `ne_tau_rel_tolerance` is converted to dimensionless rather than to `ne_tau` units, so a dimensionless quantity now works and one carrying `ne_tau` units raises `DimensionalityError`.

### Added

- **Quantity strings in case files**: a case value, including a `read_case` string override, may be a number or fraction in the variable's default units (`1.85` or `4/3`), a quantity string such as `1.85 m`, or a number on a variable whose default units are null. Grid `min` and `max` use the same rules and stay plain magnitudes until units are attached. The same applies to each species in `impurity_concentration` and `intrinsic_impurity_concentration`. On a variable with default units, a number with commas or spaces in it (`1,850 m` or `3 1/2 m`), a second number after the unit (`5 m 3`), a unit with no number or any other non-numeric value raises an error naming the variable. A warning lists the variables when some inputs with dimensions declare units and others rely on the default units. `yes`, `no`, `on` and `off` in an override are bools, as they are in the file. The limits and values in `points`, and in a plot style's `where`, may also be quantity strings (`max: 25 MW`) in place of a separate `units` entry. `radas_dir` and `radas_version` stay text, and an unquoted number for either raises an error. `set_default_units` is unchanged, so reloading a NetCDF file still treats stored values as magnitudes.
- `scalar_in_units` in `cfspopcon.unit_handling`, which converts a size-1 quantity to a float in the given units.
- Pull request template and `CODEOWNERS`. Dependabot no longer ignores `ty`, now that it is past 0.x.
- A pre-commit hook rejecting AI-attribution trailers in commit messages.

## 9.0.2 - 2026-11-24

### Changed

- **radas `1!2.0.1`**: require the current radas release. Equilibrium charge-state fractions are solved directly, and truncated OpenADAS downloads are detected and fetched again.

## 9.0.1 - 2026-10-13

### Fixed

- **`DDFusionBoschHale` reaction enabled and corrected** (#165): restored the full Bosch–Hale Table VII coefficients on the matching $\mathrm{D(d,n)^3He}$ and $\mathrm{D(d,p)T}$ branches (which were previously swapped and truncated), guarded `calc_rate_coefficient` above $100\text{ keV}$ while returning $0.0$ for $T_i \le 0$, included the identical-reactant $\tfrac{1}{2}$ factor in `calc_power_density*`, and divided `P_neutron` by the $2.45\text{ MeV}$ energy per $\mathrm{D(d,n)^3He}$ neutron in `calc_neutron_flux_to_walls`.

## 9.0.0 - 2026-09-10

This release makes cfspopcon extensible: plugin packages can add algorithms, composites, and
variables, and a case's input file can use them like the built-in ones. To support this,
importing cfspopcon runs no registration code at all. This is a breaking release, planned as a
new major version; breaking entries are marked **breaking**.

### Added

- **Plot-style reference**: a documentation page listing every key a plot yaml file may use.
- **Plugins**: `register_plugin("my_popcon_plugin")` registers a package built on cfspopcon: the default units in its `variables.yaml`, the algorithms defined in its modules, and the composites they declare. The plugin's `__init__.py` may be empty, and the bundled algorithms are always registered before any plugin. See the new "Authoring a Plugin" documentation page.
- **`plugins` section in `input.yaml`**: a case lists the plugins it uses, registered in order before the `algorithms` names are resolved. `plugins` becomes a reserved top-level input-file key.
- **`popcon_algorithms --plugin`** (repeatable): include a plugin's algorithms in the written listing file.
- **`__popcon_requires__`**: a plugin names the plugins whose algorithms its composites build on, as a module-level tuple; each requirement is registered first, and a circular requirement raises.
- **`cfspopcon.registry`**: `registry["name"]` returns the registered `Algorithm` or `CompositeAlgorithm`, `registry.register(...)` adds an algorithm, a composite, or a labelled function, and `"name" in registry` or iteration lists the registered names.
- **`CompositeAlgorithm.declare(keys, name)`**: declare a composite by the names of its components before those exist; it is built and registered with its plugin, and a missing component is a `RuntimeError` naming it. `override=True` replaces a registered algorithm of the composite's name.
- **`override` flag** on `@declare_algorithm`, `Algorithm(...)`, `Algorithm.from_single_function` and `registry.register`: deliberately replace a registered algorithm of the same name. A label's flag applies when its plugin is registered; `registry.register` consults only its own argument.
- **`algorithms_setting(variable)` and `algorithms_using(variable)`**: which registered algorithms set, or take as an input, a given variable.
- **`extend_default_units_map` and `read_default_units_from_file` exported from `cfspopcon.unit_handling`**: declare default units for new variables from code or from a `variables.yaml`-shaped file.
- **JCH profile algorithms**: `calc_jch_profiles`, `calc_jch_pedestal_peaking`. (#139)
- **Profile-selection composite algorithms**: `calc_peaking_and_analytic_profiles`, `calc_peaking_and_prf_profiles`. (#139)
- **Radial-grid algorithm**: `define_radial_grid`, which provides `rho`. (#139)
- **Forward energy-confinement algorithms**: `calc_energy_confinement_time_from_scaling` and `calc_energy_confinement_time_from_stored_energy_and_input_power`, giving `energy_confinement_time` from a known input power. (#141)
- **`calc_H98y2`**: energy confinement time relative to the ITER98y2 scaling; adds the `H98y2` output. (#141)
- **Fixed-auxiliary-power balance**: `calc_input_power_for_fixed_auxiliary_power` and the `calc_power_balance_from_input_P_aux` composite, registered so a case can list it. (#141)

### Changed

- **Importing cfspopcon registers nothing** (**breaking**): the registry fills on its first use, or at a chosen point with `discover_builtin_algorithms()`. Formula modules import without side effects, so cfspopcon works as a plain library of functions, and a new `formulas` module is picked up with no edit to any `__init__.py` (a new subfolder still needs one, even empty).
- **Construction and decoration register nothing** (**breaking**): an `Algorithm`, a decorated function, or a `CompositeAlgorithm` enters the registry only through `register_plugin` or `registry.register`.
- **The label decorator is `@declare_algorithm(return_keys=...)`** (**breaking**): a module-level decorator, exported from `cfspopcon`, replacing `@Algorithm.register_algorithm`. Update decorated functions in place; they keep their exact signatures under type checking.
- **The bundled composites are declarations** (**breaking**): `calc_peaking_and_analytic_profiles`, `calc_peaking_and_prf_profiles` and `calc_power_balance_from_input_P_aux` are declarations at module level; the runnable composite is reached through the registry, e.g. `registry["calc_power_balance_from_input_P_aux"]`.
- **Registration fails loudly and rolls back**: a module which does not import, or a composite naming an unregistered algorithm, raises; a failed `register_plugin` restores the registries, so the plugin can be fixed and registered again in the same session. Units defined with `ureg.define` are the one thing which cannot be rolled back.
- **A composite resolves at the end of its plugin's registration**: it may name any algorithm registered by then; register a plugin after the plugins it builds on, or declare them with `__popcon_requires__`.
- **A variable's default units cannot change once defined** (**breaking**): re-declaring the same units, in any spelling, is allowed; a change raises a `ValueError` naming the variable.
- **`register_plugin` and `discover_builtin_algorithms` return the names of the algorithms they added**, an empty list on a repeated call; a plugin's list excludes names its requirements added.
- **Errors and warnings suggest the fix**: a missing input names the registered algorithms which set it, an unused input suggests the nearest matching name, and an unknown algorithm suggests the nearest registered name or registering the plugin which provides it.
- **Profile form is selected by algorithm** (**breaking**): list a `calc_peaking_and_*_profiles` composite instead of setting the `density_profile_form` / `temp_profile_form` inputs; only the `popcon` command migrates the old inputs (see Deprecated). (#139)
- **`calc_analytic_profiles`, `calc_prf_profiles`** (**breaking**): take `rho` as an input instead of returning it; the `npoints` argument is removed. (#139)
- **`wraps_ufunc`** infers `output_core_dims` from the number of return units, so multi-return functions need not pass it explicitly. (#141)

### Fixed

- **Point files are valid JSON for every value**: a float whose six-figure form ended in a bare decimal point (`732029.`) gains one more figure.
- **The interactive readout under `popcon --show` works for unitful fill variables**, and shows the field's units.
- **`CompositeAlgorithm.run` warned that a supplied optional input was unused**; the check compares against every accepted input.
- **A named `CompositeAlgorithm`'s docstring** listed only its name; it now lists the components, inputs and outputs.

### Deprecated

- **`calc_peaked_profiles`**: stays registered as a placeholder which raises, naming the `calc_peaking_and_*_profiles` replacements. (#139)
- **`density_profile_form`, `temp_profile_form` inputs**: the `popcon` command accepts them with a `FutureWarning` and migrates to the matching profile composite. (#139)

### Removed

- **`skip_registration`** from `Algorithm(...)` and `Algorithm.from_single_function`: construction registers nothing, so the flag is meaningless. Delete the argument at call sites.
- **`register` / `override` arguments of `CompositeAlgorithm(...)`, and the `register` argument of `CompositeAlgorithm.from_list`**: constructors register nothing; register a composite with `registry.register(composite)`, passing `override=True` to replace.
- **`Algorithm.get_algorithm`, `Algorithm.algorithms`, `Algorithm.write_yaml`**: the registry owns its verbs: look up with `registry["name"]`, list with `list(registry)`, and write the YAML listing with `popcon_algorithms`.
- **`set_by` / `used_by` fields in `variables.yaml`**: write-only bookkeeping, and the bulk of the file; `algorithms_setting(variable)` / `algorithms_using(variable)` answer from the live registry instead.
- **`calc_1D_plasma_profiles` algorithm**: replaced by `calc_peaking_and_analytic_profiles` / `calc_peaking_and_prf_profiles`. (#139)
- **Mixed density/temperature profile forms**: a case selects a single profile family. (#139)
