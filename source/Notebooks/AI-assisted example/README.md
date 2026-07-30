# AI-Assisted Example — Replicating a Solution-Method Comparison

`algorithm_v1.md` is the specification half of this example: a unified value-function-iteration
algorithm for the stochastic neoclassical growth model with leisure choice, written out in enough
detail that an AI coding assistant can implement it without further guidance. It is the
"Algorithmic Specification" step of the Research Architect workflow, made concrete.

The benchmark it is checked against is:

> Aruoba, S. Borağan, Jesús Fernández-Villaverde, and Juan F. Rubio-Ramírez (2006).
> "Comparing solution methods for dynamic equilibrium economies."
> *Journal of Economic Dynamics & Control* 30 (8): 2477–2508.
> <https://doi.org/10.1016/j.jedc.2005.07.008>

That paper computes and simulates the same model under value function iteration, perturbation,
projection (Chebyshev and finite elements), and related methods, and reports accuracy and runtime
for each — which is exactly the comparison this example reproduces.

**The article PDF is not kept in this repository.** It is Elsevier-copyrighted and this repo is
public, so the copies that used to sit here (`comparison.pdf`, the full article, and `paper.pdf`, a
15-page extract) were moved to the instructor's local `_private-readings/` folder. Read it through
your library's subscription or the DOI above.
