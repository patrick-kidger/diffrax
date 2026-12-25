import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import optimistix as optx
import pytest

from .helpers import tree_allclose


# Basic test
def _fn1(x, args):
    return x + 2


# PyTree-valued iteration
def _fn2(x, args):
    a, b = x
    return a - b, b


# Nontrivial interactions between inputs
@jax.jit
def _fn3(x, args):
    mlp = eqx.nn.MLP(4, 4, 256, 2, key=jr.PRNGKey(678))
    dynamic, static = eqx.partition(mlp, eqx.is_array)
    dynamic = jtu.tree_map(lambda x: x * 0.1, dynamic)
    mlp = eqx.combine(dynamic, static)
    return mlp(x) - x


# PyTree-valued argument
def _fn4(x, args):
    a, b = args
    return a * x + b


def test_very_chord():
    tol = 1e-6
    solver = diffrax.VeryChord(rtol=tol, atol=tol)

    x1 = jnp.array(-1.0)
    args1 = None
    grads1 = None

    x2 = (jnp.array(1.0), -0.1)
    args2 = None
    grads2 = None

    x3 = jnp.array([0.1, 0.1, -0.1, -0.05])
    args3 = None
    grads3 = None

    x4 = jnp.array(-2.0)
    args4 = (jnp.array(0.1), jnp.array(2.0))
    grads4 = (jnp.array(200.0), jnp.array(-10.0))

    for fn, x, args, grads in (
        (_fn1, x1, args1, grads1),
        (_fn2, x2, args2, grads2),
        (_fn3, x3, args3, grads3),
        (_fn4, x4, args4, grads4),
    ):
        # Make sure the test is valid
        out = fn(x, args)
        assert jtu.tree_structure(out) == jtu.tree_structure(x)

        def _assert_shape(a, b):
            assert jnp.shape(a) == jnp.shape(b)

        jtu.tree_map(_assert_shape, out, x)

        # Chord method
        zero = jtu.tree_map(jnp.zeros_like, x)
        sol = optx.root_find(fn, solver, x, args, max_steps=100)
        assert sol.result == optx.RESULTS.successful
        assert tree_allclose(fn(sol.value, args), zero, rtol=tol, atol=tol)

        # Very chord method
        init_state = optx.root_find(fn, solver, x, args, max_steps=0, throw=False).state
        sol = optx.root_find(
            fn, solver, x, args, max_steps=100, options=dict(init_state=init_state)
        )
        assert sol.result == optx.RESULTS.successful
        assert tree_allclose(fn(sol.value, args), zero, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "solver,k", ((diffrax.Kvaerno3(), 1e6), (diffrax.Kvaerno5(), 1e8))
)
def test_very_chord_divergence_stays_finite_under_autodiff(solver, k):
    with jax.enable_x64(), jax.debug_nans(True):

        def vf(t, y, k):
            return k * t * (1.0 - y**2)

        def solve(k, adjoint):
            sol = diffrax.diffeqsolve(
                diffrax.ODETerm(vf),
                solver,
                t0=0.0,
                t1=0.03,
                dt0=0.03,
                y0=jnp.asarray(0.0),
                args=k,
                stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-9),
                adjoint=adjoint,
            )
            assert sol.ys is not None
            return sol.ys[-1]

        k = jnp.asarray(k)
        primal = solve(k, diffrax.ForwardMode())
        jvp_p, jvp_t = jax.jvp(
            lambda q: solve(q, diffrax.ForwardMode()), (k,), (jnp.ones_like(k),)
        )
        grad = jax.grad(lambda q: solve(q, diffrax.RecursiveCheckpointAdjoint()))(k)

        assert jnp.isfinite(primal) and jnp.allclose(primal, 1.0, atol=1e-9)
        assert jnp.isfinite(jvp_p) and jnp.isfinite(jvp_t)
        assert jnp.isfinite(grad)
        assert jnp.allclose(jvp_t, grad, rtol=1e-5, atol=1e-18)


def test_very_chord_multiscale_and_step1_overflow():
    with jax.enable_x64(), jax.debug_nans(True):
        solver = diffrax.VeryChord(rtol=1e-6, atol=1e-12)

        # Multi-scale converging system: large component has tiny absolute drift
        # well inside rtol * |y_big|, while small component contracts cleanly.
        def multiscale_fn(y, _):
            big, small = y
            return (
                (big - 1e12) + 1e4 * (small - 1e-3) ** 2,
                (small - 1e-3) + 0.2 * (small - 1e-3) ** 2,
            )

        y0 = (jnp.asarray(1e12 + 1e-4), jnp.asarray(1e-3 + 1e-4))
        sol = optx.root_find(multiscale_fn, solver, y0, None, max_steps=20)
        assert sol.result == optx.RESULTS.successful

        # Step-1 subtraction overflow (`diff` finite, `new_y = -inf`, which makes
        # `diff / scale == 0.0`) must not be mistaken for convergence and must roll
        # back to finite `y0`.
        def blowup_subtract(y, _):
            return (y + 1e308) + 1e308

        sol_div = optx.root_find(
            blowup_subtract,
            solver,
            jnp.asarray(-1e308),
            None,
            max_steps=10,
            throw=False,
        )
        assert sol_div.result == optx.RESULTS.nonlinear_divergence
        assert sol_div.stats["num_steps"] == 2
        assert jnp.isfinite(sol_div.value)

        # Linear-solve overflow must also roll `value` back to finite `y0`.
        def blowup_linsolve(y, _):
            return 1e-300 * y - 1e200

        sol_lin = optx.root_find(
            blowup_linsolve, solver, jnp.asarray(1.0), None, max_steps=10, throw=False
        )
        assert sol_lin.result != optx.RESULTS.successful
        assert jnp.isfinite(sol_lin.value)
