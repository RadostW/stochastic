import pychastic.vectorized_I_generation

import jax
import jax.numpy as jnp


def test_make_D_mat():
    noiseterms = 2
    p = 3

    eta = 0 * jnp.arange(noiseterms * p).reshape(noiseterms, p)
    zeta = 2 * jnp.arange(noiseterms * p).reshape(noiseterms, p)

    D_mat = pychastic.vectorized_I_generation.make_D_mat(eta, zeta)
    D_mat_loopy = pychastic.vectorized_I_generation.make_D_mat_loopy(eta, zeta)

    assert jnp.allclose(D_mat, D_mat_loopy)

    eta = 2 * jnp.arange(noiseterms * p).reshape(noiseterms, p)
    zeta = 0 * jnp.arange(noiseterms * p).reshape(noiseterms, p)

    D_mat = pychastic.vectorized_I_generation.make_D_mat(eta, zeta)
    D_mat_loopy = pychastic.vectorized_I_generation.make_D_mat_loopy(eta, zeta)

    assert jnp.allclose(D_mat, D_mat_loopy)

    eta = 3 * jnp.arange(noiseterms * p).reshape(noiseterms, p)
    zeta = 5 * jnp.arange(noiseterms * p).reshape(noiseterms, p)

    D_mat = pychastic.vectorized_I_generation.make_D_mat(eta, zeta)
    D_mat_loopy = pychastic.vectorized_I_generation.make_D_mat_loopy(eta, zeta)

    assert jnp.allclose(D_mat, D_mat_loopy)


def test_vectorized_make_D_mat():
    noiseterms = 2
    p = 3
    steps = 4

    eta = 3 * jnp.arange(steps * noiseterms * p).reshape(steps, noiseterms, p)
    zeta = 5 * jnp.arange(steps * noiseterms * p).reshape(steps, noiseterms, p)

    vectorized_result = pychastic.vectorized_I_generation.vectorized_make_D_mat(
        eta, zeta
    )

    for j in range(steps):
        assert jnp.allclose(
            vectorized_result[j],
            pychastic.vectorized_I_generation.make_D_mat(eta[j], zeta[j]),
        )


def test_make_D_mat_unrelated_eta_zeta():
    # The cases above use eta proportional to zeta (or zero), where the
    # zeta * eta products of the first and third sums cancel. Random arrays
    # do not (issue #15).
    for seed in range(5):
        key_eta, key_zeta = jax.random.split(jax.random.PRNGKey(seed))
        eta = jax.random.normal(key_eta, (3, 4))
        zeta = jax.random.normal(key_zeta, (3, 4))

        D_mat = pychastic.vectorized_I_generation.make_D_mat(eta, zeta)
        D_mat_loopy = pychastic.vectorized_I_generation.make_D_mat_loopy(eta, zeta)

        assert jnp.allclose(D_mat, D_mat_loopy, atol=1e-6)


def test_make_D_mat_single_term():
    # p = 2 and only eta_(1,2), zeta_(2,1), zeta_(3,1) nonzero (1-based):
    # only the third sum contributes, through r = 2, l = 1, giving
    # D_(1,2,3) = 1/2 * 1 / (pi^2 2^(5/2)).
    eta = jnp.zeros((3, 2)).at[0, 1].set(1.0)
    zeta = jnp.zeros((3, 2)).at[1, 0].set(1.0).at[2, 0].set(1.0)
    expected = 1 / (8 * jnp.sqrt(2.0) * jnp.pi ** 2)

    for make in (
        pychastic.vectorized_I_generation.make_D_mat,
        pychastic.vectorized_I_generation.make_D_mat_loopy,
    ):
        assert jnp.isclose(make(eta, zeta)[0, 1, 2], expected)

if __name__ == "__main__":
    test_make_D_mat()
