# The Morita class of the Fibonacci Hecke category of type A₃

[Manuscript](Morita_Classification.pdf) · [LaTeX source](Morita_Classification.tex)

Theorem 1.1 classifies the complex fusion categories categorically Morita equivalent to the exceptional rank-seven subfactor even category. Table 1 identifies all seven categories, counts the Hecke module categories producing each, and records their ranks and invertible objects. The simple dimension multisets appear in Section 10.

| Hecke module rank | Module classes | Rank of the dual | Model |
|---:|---:|---:|---|
| 2 | 2 | 7 | Exceptional even category |
| 4 | 2 | 8 | Bimodules over 1 ⊕ X₅ in the exceptional even category |
| 8 | 2 | 8 | Induced rank-two module of the adjacent A₂ parabolic |
| 10 | 1 | 7 | Bimodules over 1 ⊕ [2132] ⊕ [12321] in the Hecke category |
| 12 | 1 | 12 | Module induced from the regular Fibonacci bimodule of the endpoint parabolic |
| 16 | 2 | 12 | Module induced from the odd part of the 2D2 subfactor |
| 24 | 1 | 24 | Regular Hecke module |

## Reproducing the calculations

Run Python 3.10 or later with NumPy and SymPy installed, from the directory containing this README. Leave assertions enabled. Each command reads the files supplied in the archive. The two reconstructions of the flat connection take longer than the small integer enumerations.

| Command | Calculation |
|---|---|
| `python certificates/modular_datum.py` | Verifies the input rank-29 modular datum |
| `python certificates/rank_two_dual.py` | Checks the rank-24 central restriction, dimensions and Fibonacci-generator tests |
| `python certificates/rank_eight_dual.py` | Checks the rank-eight restriction calculation used to identify the Hecke Morita class |
| `python certificates/algebra_witness.py` | Verifies both associativity channels of the algebra on 1 ⊕ X₆ |
| `python certificates/hecke_actions.py` | Enumerates the three-generator graphs and minimum internal ends |
| `python certificates/mixed_rank_two.py` | Enumerates the relative functor dimensions and both actions between rank-two modules |
| `python certificates/h4_rank_bound.py` | Verifies the modular obstruction to a fixed rank-two module under endpoint exchange |
| `python certificates/algebra_x5.py` | Computes the multiplication on 1 ⊕ X₅ and proves uniqueness from the associativity matrix |
| `python certificates/rank_four_profiles.py` | Checks the rectangular Gram matrix and its two possible dimension profiles |
| `python certificates/rank_ten_algebra.py` | Constructs the three-summand algebra in the regular Hecke path model and verifies uniqueness and module rank |
| `python certificates/morita_profiles.py` | Enumerates restriction matrices and excludes the extra dual dimension profiles |
| `python certificates/verify_self_braiding.py` | Computes the braiding traces and third indicator in Appendix A |
| `python certificates/second_generator.py` | Reconstructs the connection for the other minimum odd generator and checks the shading exchange on all oriented cells |
| `python certificates/flat_transport.py` | Independently reconstructs the even fusion tensors on both shadings |

The rank-seven fusion tensor, rank-29 modular datum and flat connection are the data of the [rank-seven classification](https://hexagonmath.org/2612.01122v1). The diagram-extension certificate uses [Tang's Appendix A](https://hexagonmath.org/2611.00362v1). Its JSON identifies the CHEVIE source and ordering. Supplying Tang's TeX source as an optional argument to `h4_rank_bound.py` also compares these entries to the published encoding. The programs use exact integer, rational, or algebraic-number arithmetic for their conclusions.

## Building the manuscript

Use a full TeX Live installation and run `latexmk -pdf Morita_Classification.tex`. The single-file source includes the bibliography.
