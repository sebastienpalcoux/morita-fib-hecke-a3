# The Morita class of the Fibonacci Hecke category of type A₃

**Huixuan He, Zhengwei Liu, and Sebastien Palcoux**

*GPT-6.2 Astra assisted with the research and preparation of this manuscript. Complete human verification is pending.*

[Manuscript (PDF)](Morita_Classification.pdf) · [LaTeX source](Morita_Classification.tex) · [Certificates](certificates/) · [Download the complete ZIP](https://github.com/sebastienpalcoux/morita-fib-hecke-a3/archive/refs/heads/main.zip)

The positive Fibonacci Hecke category of type A₃ and the exceptional rank-seven subfactor even category are Morita equivalent. Theorem 1.1 identifies seven tensor equivalence classes in their Morita class. Eleven indecomposable semisimple module categories over the Hecke category give rise to these seven duals.

The table follows Table 1 of the manuscript. The second column counts module equivalence classes, and the fourth counts invertible simple objects in the dual. Section 10 gives the simple Frobenius–Perron dimensions.

| Module rank | Module classes | Dual rank | Invertibles | Representative of the dual |
|---:|---:|---:|---:|---|
| 2 | 2 | 7 | 1 | Principal exceptional even category |
| 4 | 2 | 8 | 2 | Bimodules over 1 ⊕ X₅ in the exceptional even category |
| 8 | 2 | 8 | 1 | Dual of the induced rank-two A₂ module |
| 10 | 1 | 7 | 1 | Bimodules over 1 ⊕ [2132] ⊕ [12321] in the Hecke category |
| 12 | 1 | 12 | 1 | Dual induced from the regular Fibonacci bimodule on the endpoint parabolic |
| 16 | 2 | 12 | 2 | Dual induced from the odd part of the 2D2 subfactor on an adjacent parabolic |
| 24 | 1 | 24 | 1 | Fibonacci Hecke category of type A₃ |

## Reproducing the calculations

Use Python 3.10 or later with NumPy and SymPy installed. Run the commands from the directory containing this README with assertions enabled. Each command links to its source and uses the data supplied here. The two reconstructions of the flat connection take longer than the small integer enumerations.

| Command | Calculation |
|---|---|
| [`python certificates/modular_datum.py`](certificates/modular_datum.py) | Verifies the input rank-29 modular datum |
| [`python certificates/rank_two_dual.py`](certificates/rank_two_dual.py) | Checks the rank-24 central restriction, dimensions and Fibonacci-generator tests |
| [`python certificates/rank_eight_dual.py`](certificates/rank_eight_dual.py) | Checks the rank-eight restriction calculation used to identify the Hecke Morita class |
| [`python certificates/algebra_witness.py`](certificates/algebra_witness.py) | Verifies both associativity channels of the algebra on 1 ⊕ X₆ |
| [`python certificates/hecke_actions.py`](certificates/hecke_actions.py) | Enumerates the three-generator graphs and minimum internal ends |
| [`python certificates/mixed_rank_two.py`](certificates/mixed_rank_two.py) | Enumerates the relative functor dimensions and both actions between rank-two modules |
| [`python certificates/h4_rank_bound.py`](certificates/h4_rank_bound.py) | Verifies the modular obstruction to a fixed rank-two module under endpoint exchange |
| [`python certificates/algebra_x5.py`](certificates/algebra_x5.py) | Computes the multiplication on 1 ⊕ X₅ and proves uniqueness from the associativity matrix |
| [`python certificates/rank_four_profiles.py`](certificates/rank_four_profiles.py) | Checks the rectangular Gram matrix and its two possible dimension profiles |
| [`python certificates/rank_ten_algebra.py`](certificates/rank_ten_algebra.py) | Constructs the three-summand algebra in the regular Hecke path model and verifies uniqueness and module rank |
| [`python certificates/morita_profiles.py`](certificates/morita_profiles.py) | Enumerates restriction matrices and excludes the extra dual dimension profiles |
| [`python certificates/verify_self_braiding.py`](certificates/verify_self_braiding.py) | Computes the braiding traces and third indicator in Appendix A |
| [`python certificates/second_generator.py`](certificates/second_generator.py) | Reconstructs the connection for the other minimum odd generator and checks the shading exchange on all oriented cells |
| [`python certificates/flat_transport.py`](certificates/flat_transport.py) | Independently reconstructs the even fusion tensors on both shadings |

### Data and shared code

The [rank-seven fusion tensor](certificates/candidate.json), [rank-29 modular datum](certificates/modular_datum.json) and [flat connection](certificates/connection57.json) come from the [rank-seven classification](https://hexagonmath.org/2612.01122v1). The [original files](https://github.com/sebastienpalcoux/grothendieck-ring-classification/tree/552cfaf78b7529f456b0158127eea942f0ec348c/manuscripts/rank7/noncommutative/certificates) are linked at the revision used here. The local [flat transport program](certificates/flat_transport.py) includes the dual labeling so that it can run independently.

The [multiplication coefficients](certificates/algebra_coefficients.json) are the nineteen entries used in Section 5. The [matrix routines](certificates/phi_matrix.py) implement exact arithmetic over ℚ(φ, i).

The [diagram-extension data](certificates/h4_rank_bound.json) record the CHEVIE source and ordering used in [Tang’s Appendix A](https://hexagonmath.org/2611.00362v1). Passing Tang’s TeX source as an optional argument to [h4_rank_bound.py](certificates/h4_rank_bound.py) also compares these entries with the published encoding.

## Building the manuscript

Use a full TeX Live installation and run `latexmk -pdf Morita_Classification.tex`. The single-file source includes the bibliography.
