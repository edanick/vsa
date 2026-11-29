# Vector symbolic architecture (VSA)

Vector symbolic architecture for Silver. A hypervector is a dense `float64`
vector; a model chooses its alphabet and binding/inversion rules. One shared
contract exposes binding, bundling, permutation, inversion, similarity,
associative memory, and centroid classification over the same hypervector type.

## Ownership and layering

- **Layer:** neural-network family (layer 4 of `artificial/NOTE.md`). Built on
  the shared numerical foundation; does not fork a tensor engine.
- **Depends on:** `ndarray.qs` (vendored at `deps/ndarray.qs`, refreshed when
  rebuilt). Uses its `RandomSource` for reproducible randomness and its `math`
  standard-library module for `sqrt`, `sin`, `cos`, and `pi`.
- **Owns:** hypervector algebra, model selection, binding/unbinding, bundling,
  permutation, inversion, similarity, hash tables, multisets, sequences, cleanup,
  associative memory, centroid classification, and a Fourier phasor variant.
- **Must not duplicate:** dense storage and matrix arithmetic belong to
  `ndarray.qs`; this bundle does not own a second numeric container. Randomness
  uses `RandomSource`. Shared metric calculations reuse `cosineSimilarity` and
  `dotSimilarity` here.

## Modules

| Module | Source file | Responsibility |
| --- | --- | --- |
| `vsa` | `src/vsa.sr` | Hypervector type, model enum, operations, memory, classifier, Fourier variant. |

## Models

`HypervectorModel`:

| Member | Alphabet | Binding | Inversion | Bundling |
| --- | --- | --- | --- | --- |
| `BinarySpatterCode` | `0` / `1` | XOR | self inverse | majority vote, tie to inactive |
| `MultiplyAddPermute` | `-1` / `+1` | componentwise multiply | self inverse | componentwise sum |
| `HolographicReducedRepresentation` | real unit vector | circular convolution | circular correlation `inv[k]=a[(n-k) mod n]` | componentwise sum |

`FourierHypervector` implements a complex phasor variant: per-component complex
multiply for binding, conjugation for inversion, componentwise add for
bundling, cyclic permutation, per-component magnitude normalization, and real
inner product normalized by magnitude. Silver has no complex number type, so a
phasor is stored as separate real and imaginary `float64[]` arrays.

## Public API

### `Hypervector`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `Hypervector` | `construct(HypervectorModel model, float64[] components)` | Dense hypervector; components are copied. |
| `model` | `HypervectorModel model()` | Model kind. |
| `dimensions` | `int dimensions()` | Number of components. |
| `at` | `float64 at(int index)` | One component; `LengthException` if out of range. |
| `components` | `float64[] components()` | Copy of all components. |
| `copied` | `Hypervector copied()` | Independent copy. |

### Construction

| Function | Signature | Behavior |
| --- | --- | --- |
| `hypervectorEmpty` | `Hypervector hypervectorEmpty(HypervectorModel model, int dimensions)` | Zero vector. Bundling identity for summing models; binary spatter code cannot represent empty exactly. |
| `hypervectorIdentity` | `Hypervector hypervectorIdentity(HypervectorModel model, int dimensions)` | Binding identity. XOR zero; all ones; `[1,0,...,0]`. |
| `hypervectorRandom` | `Hypervector hypervectorRandom(HypervectorModel model, int dimensions, RandomSource randomness)` | Independent random hypervector. BSC active p=1/2; MAP ±1 p=1/2; HRR Gaussian unit-normalized. |

### Binding

| Function | Signature | Behavior |
| --- | --- | --- |
| `bind` | `Hypervector bind(Hypervector left, Hypervector right)` | Binding; requires same model and dimensionality. |
| `inverse` | `Hypervector inverse(Hypervector vector)` | Binding inverse. |
| `unbind` | `Hypervector unbind(Hypervector key, Hypervector bound)` | `bind(inverse(key), bound)`. |
| `negative` | `Hypervector negative(Hypervector vector)` | Bundling inverse. BSC logical not; others negation. |

### Bundling

| Function | Signature | Behavior |
| --- | --- | --- |
| `bundle` | `Hypervector bundle(Hypervector left, Hypervector right)` | Bundle two. |
| `multiset` | `Hypervector multiset(Hypervector[] vectors)` | Bundle many; not normalized. |
| `bundleSequence` | `Hypervector bundleSequence(Hypervector[] vectors)` | First value permuted `n-1`, last not permuted. |
| `hashTable` | `Hypervector hashTable(Hypervector[] keys, Hypervector[] values)` | `multiset(bind(key_i, value_i))`; equal lengths. |
| `permute` | `Hypervector permute(Hypervector vector, int shifts)` | Cyclic rotation; positive toward higher indices; `-shifts` undoes `shifts`. |
| `normalize` | `Hypervector normalize(Hypervector vector)` | BSC copy; MAP `+1` if `>0` else `-1`; HRR unit L2. |

### Similarity

| Function | Signature | Behavior |
| --- | --- | --- |
| `dotSimilarity` | `float64 dotSimilarity(Hypervector left, Hypervector right)` | Inner product; BSC maps `0->+1`, `1->-1`. |
| `cosineSimilarity` | `float64 cosineSimilarity(Hypervector left, Hypervector right)` | Normalized inner product; BSC `dot/dimensions`; zero magnitude -> `0.0`. |
| `hammingSimilarity` | `int hammingSimilarity(Hypervector left, Hypervector right)` | Count of equal components. |
| `cleanup` | `Hypervector cleanup(Hypervector query, Hypervector[] memory, float64 threshold)` | Most similar memory entry; `ArgumentException` if best below threshold. |

### Memory and classification

| Type | Behavior |
| --- | --- |
| `AssociativeMemory` | `construct(HypervectorModel model, int dimensions)`; `add`, `count`, `nearestIndex`, `query`, `scores`. Nearest by cosine. |
| `CentroidClassifier` | `construct(HypervectorModel model, int dimensions, int classCount)`; `add(sample, classIndex, learningRate)`, `predict`, `scores`, `reset`. Class prototypes are summed; prediction argmax cosine. |

### Fourier phasor variant

`FourierHypervector` `construct(float64[] real, float64[] imaginary)`; `fourierEmpty`, `fourierIdentity`, `fourierRandom`, `fourierBind`, `fourierInverse`, `fourierUnbind`, `fourierNegative`, `fourierBundle`, `fourierMultiset`, `fourierPermute`, `fourierNormalize`, `fourierSimilarity`.

### Vector-derived transformation binding

`VectorDerivedHypervector` `construct(float64[] components)`; perfect-square
dimensionality `m*m`. `vectorDerivedEmpty`, `vectorDerivedIdentity`
(`I/sqrt(m)`), `vectorDerivedRandom`, `vectorDerivedBind`
(`sqrt(m) * bMatrix * aBlock` per block), `vectorDerivedInverse` (transpose),
`vectorDerivedUnbind`, `vectorDerivedNegative`, `vectorDerivedBundle`,
`vectorDerivedMultiset`, `vectorDerivedPermute`, `vectorDerivedNormalize`,
`vectorDerivedDotSimilarity`, `vectorDerivedCosineSimilarity`.

## Build and test

```sh
silverc vsa.srp                 # build vsa.qs
silverc vsa_checks.srp          # build checks against vsa.qs
tests/output/vsa_checks.exe     # run checks; exit 0 means all held
```

A consumer vendors `vsa.qs` and `deps/ndarray.qs`, lists them under `imports`,
and imports symbols, e.g. `import * from vsa;`.

## Validation performed

`tests/vsa_checks.sr` builds and runs. It checks: BSC XOR bind/unbind and
self-inverse; MAP multiply bind/unbind, self-inverse, bipolar normalize;
HRR unit length, approximate unbind recovery, identity, inverse, circular
convolution identity; permute inverse and commutation with MAP binding;
multiset; hash table; bundle sequence; hamming; cleanup; associative memory;
centroid classifier; Fourier bind/unbind, identity, permute inverse, negative,
per-component normalization. Migration-only study ports are under
`artificial/temporary ports/vector symbolic/`, not production source.

## Known limitations

- Dense `float64` only; no sparse hypervectors, no GPU execution.
- BSC empty is not a bundling identity; majority-vote ties break to inactive.
- HRR unbinding is approximate; no exact inverse.
- Fourier and vector-derived variants are separate from `HypervectorModel`; no
  full model-interchange contract across `Hypervector`, `FourierHypervector`,
  and `VectorDerivedHypervector`.
- No binary sparse block codes, no embeddings (level/thermometer/random-index),
  no resonator networks, no sparse distributed memory, no Hopfield memory, no
  modern Hopfield, no attention memory, no vocabulary type.
