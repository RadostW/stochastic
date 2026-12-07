import pychastic.vectorized_I_generation
import pychastic.wiener_integral_moments

import jax  # for PRNGKey generation
import jax.numpy as jnp
import numpy as np
import itertools
import pprint


def test_integral_generation_euler():
    tested_scheme = "euler"

    # Prepare values of means and second moments = E(XY)
    tested_integrals = [[1], [2], [0]]  # [dW1,dW2,dt]
    tested_labels = ["d_w1", "d_w2", "d_t"]
    target_means = jnp.array(
        [pychastic.wiener_integral_moments.E(idx)(1) for idx in tested_integrals]
    )
    target_mean_products = jnp.array(
        [
            pychastic.wiener_integral_moments.E2(idx, idy)(1)
            for (idx, idy) in itertools.product(tested_integrals, tested_integrals)
        ]
    )

    samples_exponent = 14
    z_score_cutoff = 5

    seed = 0
    key = jax.random.PRNGKey(seed)
    sample_integrals = pychastic.vectorized_I_generation.get_wiener_integrals(
        key, scheme=tested_scheme, steps=2 ** samples_exponent, noise_terms=2
    )

    sample_integrals = jnp.array(
        [
            sample_integrals["d_w"][:, 0],
            sample_integrals["d_w"][:, 1],
            jnp.ones_like(sample_integrals["d_w"][:, 0]),
        ]
    ).T

    sample_means = jnp.mean(sample_integrals, axis=0)
    sample_mean_products = jnp.array(
        [
            jnp.mean(x * y)
            for (x, y) in itertools.product(sample_integrals.T, sample_integrals.T)
        ]
    )

    means_close = jnp.isclose(
        sample_means, target_means, atol=z_score_cutoff * 2 ** (-samples_exponent / 2)
    )
    means_error = sample_means - target_means
    assert means_close.all(), "Expected values incorrect \n" + str(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(means_close, means_error, tested_labels)
        }
    )

    products_close = jnp.isclose(
        sample_mean_products,
        target_mean_products,
        atol=z_score_cutoff * 2 ** (-samples_exponent / 2),
    )
    products_error = sample_mean_products - target_mean_products
    assert products_close.all(), "Expected products incorrect \n" + str(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(
                products_close,
                products_error,
                itertools.product(tested_labels, tested_labels),
            )
        }
    )


def test_integral_generation_milstein():
    tested_scheme = "milstein"

    # Prepare values of means and second moments = E(XY)
    tested_integrals = [[1, 1], [1, 2], [2, 1], [2, 2], [1], [2], [0]]  # [dW1,dW2,dt]
    tested_labels = [
        "d_w1 d_w1",
        "d_w1 d_w2",
        "d_w2 d_w1",
        "d_w2 d_w2",
        "d_w1",
        "d_w2",
        "d_t",
    ]
    target_means = jnp.array(
        [pychastic.wiener_integral_moments.E(idx)(1) for idx in tested_integrals]
    )
    target_mean_products = jnp.array(
        [
            pychastic.wiener_integral_moments.E2(idx, idy)(1)
            for (idx, idy) in itertools.product(tested_integrals, tested_integrals)
        ]
    )

    samples_exponent = 14
    z_score_cutoff = 5

    seed = 0
    key = jax.random.PRNGKey(seed)
    sample_integrals = pychastic.vectorized_I_generation.get_wiener_integrals(
        key, scheme=tested_scheme, steps=2 ** samples_exponent, noise_terms=2
    )

    sample_integrals = jnp.array(
        [
            sample_integrals["d_ww"][:, 0, 0],
            sample_integrals["d_ww"][:, 0, 1],
            sample_integrals["d_ww"][:, 1, 0],
            sample_integrals["d_ww"][:, 1, 1],
            sample_integrals["d_w"][:, 0],
            sample_integrals["d_w"][:, 1],
            jnp.ones_like(sample_integrals["d_w"][:, 0]),
        ]
    ).T

    sample_means = jnp.mean(sample_integrals, axis=0)
    sample_mean_products = jnp.array(
        [
            jnp.mean(x * y)
            for (x, y) in itertools.product(sample_integrals.T, sample_integrals.T)
        ]
    )

    means_close = jnp.isclose(
        sample_means, target_means, atol=z_score_cutoff * 2 ** (-samples_exponent / 2)
    )
    means_error = sample_means - target_means
    assert means_close.all(), "Expected values incorrect \n" + str(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(means_close, means_error, tested_labels)
        }
    )

    products_close = jnp.isclose(
        sample_mean_products,
        target_mean_products,
        atol=z_score_cutoff * 2 ** (-samples_exponent / 2),
    )
    products_error = sample_mean_products - target_mean_products
    assert products_close.all(), "Expected products incorrect \n" + str(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(
                products_close,
                products_error,
                itertools.product(tested_labels, tested_labels),
            )
        }
    )


def test_integral_generation_wagner_platen_1d():
    tested_scheme = "wagner_platen"

    # Prepare values of means and second moments = E(XY)
    tested_integrals = [[1, 1, 1], [1, 0], [0, 1], [1, 1], [1], [0]]  # [dW1,dW2,dt]
    tested_labels = ["d_www", "d_wt", "d_tw", "d_ww", "d_w", "d_t"]
    target_means = jnp.array(
        [pychastic.wiener_integral_moments.E(idx)(1) for idx in tested_integrals]
    )
    target_mean_products = jnp.array(
        [
            pychastic.wiener_integral_moments.E2(idx, idy)(1)
            for (idx, idy) in itertools.product(tested_integrals, tested_integrals)
        ]
    )

    samples_exponent = 14
    z_score_cutoff = 5

    seed = 0
    key = jax.random.PRNGKey(seed)
    sample_integrals = pychastic.vectorized_I_generation.get_wiener_integrals(
        key, scheme=tested_scheme, steps=2 ** samples_exponent, noise_terms=1
    )

    sample_integrals = jnp.array(
        [
            sample_integrals["d_www"][:, 0, 0, 0],
            sample_integrals["d_wt"][:, 0, 0],
            sample_integrals["d_tw"][:, 0, 0],
            sample_integrals["d_ww"][:, 0, 0],
            sample_integrals["d_w"][:, 0],
            jnp.ones_like(sample_integrals["d_w"][:, 0]),
        ]
    ).T

    sample_means = jnp.mean(sample_integrals, axis=0)
    sample_mean_products = jnp.array(
        [
            jnp.mean(x * y)
            for (x, y) in itertools.product(sample_integrals.T, sample_integrals.T)
        ]
    )

    means_close = jnp.isclose(
        sample_means, target_means, atol=z_score_cutoff * 2 ** (-samples_exponent / 2)
    )
    means_error = sample_means - target_means
    assert means_close.all(), "Expected values incorrect \n" + str(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(means_close, means_error, tested_labels)
        }
    )

    products_close = jnp.isclose(
        sample_mean_products,
        target_mean_products,
        atol=z_score_cutoff * 2 ** (-samples_exponent / 2),
    )
    products_error = sample_mean_products - target_mean_products
    assert products_close.all(), "Expected products incorrect \n" + str(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(
                products_close,
                products_error,
                itertools.product(tested_labels, tested_labels),
            )
        }
    )


def test_integral_generation_wagner_platen():
    tested_scheme = "wagner_platen"

    # Prepare values of means and second moments = E(XY)

    tested_integrals = list()
    tested_labels = list()

    for i, j, k in itertools.product(range(0, 3), repeat=3):
        zeros = (i == 0) + (j == 0) + (k == 0)
        if zeros == 0:
            tested_integrals += [[i, j, k]]
            tested_labels += [f"d_{i}{j}{k}"]

    for i, j in itertools.product(range(0, 3), repeat=2):
        zeros = (i == 0) + (j == 0)
        if zeros != 2:
            tested_integrals += [[i, j]]
            tested_labels += [f"d_{i}{j}"]

    for (i,) in itertools.product(range(0, 3), repeat=1):
        zeros = i == 0
        if zeros != 1:
            tested_integrals += [[i]]
            tested_labels += [f"d_{i}"]

    tested_integrals += [[0], [0, 0]]
    tested_labels += ["d_0", "d_00"]

    target_means = jnp.array(
        [pychastic.wiener_integral_moments.E(idx)(1) for idx in tested_integrals]
    )
    target_mean_products = jnp.array(
        [
            pychastic.wiener_integral_moments.E2(idx, idy)(1)
            for (idx, idy) in itertools.product(tested_integrals, tested_integrals)
        ]
    )

    samples_exponent = 12
    z_score_cutoff = 5

    seed = 0
    key = jax.random.PRNGKey(seed)
    sample_integrals = pychastic.vectorized_I_generation.get_wiener_integrals(
        key, scheme=tested_scheme, steps=2 ** samples_exponent, noise_terms=2, p=50
    )

    sample_integrals = jnp.array(
        [
            sample_integrals["d_www"][:, 0, 0, 0],
            sample_integrals["d_www"][:, 0, 0, 1],
            sample_integrals["d_www"][:, 0, 1, 0],
            sample_integrals["d_www"][:, 0, 1, 1],
            sample_integrals["d_www"][:, 1, 0, 0],
            sample_integrals["d_www"][:, 1, 0, 1],
            sample_integrals["d_www"][:, 1, 1, 0],
            sample_integrals["d_www"][:, 1, 1, 1],
            sample_integrals["d_tw"][:, 0, 0],
            sample_integrals["d_tw"][:, 0, 1],
            sample_integrals["d_wt"][:, 0, 0],
            sample_integrals["d_ww"][:, 0, 0],
            sample_integrals["d_ww"][:, 0, 1],
            sample_integrals["d_wt"][:, 1, 0],
            sample_integrals["d_ww"][:, 1, 0],
            sample_integrals["d_ww"][:, 1, 1],
            sample_integrals["d_w"][:, 0],
            sample_integrals["d_w"][:, 1],
            jnp.ones_like(sample_integrals["d_w"][:, 0]),  # d_0 = dt
            0.5 * jnp.ones_like(sample_integrals["d_w"][:, 0]),  # d_00 = dt^2/2
        ]
    ).T

    sample_means = jnp.mean(sample_integrals, axis=0)
    sample_mean_products = jnp.array(
        [
            jnp.mean(x * y)
            for (x, y) in itertools.product(sample_integrals.T, sample_integrals.T)
        ]
    )

    means_close = jnp.isclose(
        sample_means, target_means, atol=z_score_cutoff * 2 ** (-samples_exponent / 2)
    )
    means_error = sample_means - target_means
    assert means_close.all(), "Expected values incorrect \n" + str(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(means_close, means_error, tested_labels)
        }
    )

    products_close = jnp.isclose(
        sample_mean_products,
        target_mean_products,
        atol=z_score_cutoff * 2 ** (-samples_exponent / 2),
    )
    products_error = sample_mean_products - target_mean_products

    far_entries = jnp.logical_not(products_close)

    far_products_labels = [
        x + y
        for x, y in np.array(list(itertools.product(tested_labels, tested_labels)))[
            far_entries
        ]
    ]

    assert products_close.all(), "Expected products incorrect \n" + pprint.pformat(
        {
            label: (bool(flag), float(error))
            for (flag, error, label) in zip(
                products_close[far_entries],
                products_error[far_entries],
                far_products_labels,
            )
        }
    )


def test_wagner_platen_www_symmetric_part():
    # For any path, the sum of the Ito integrals I_(a,b,c) over the six orderings of
    # (a,b,c) is W_a W_b W_c - (d_ab W_c + d_ac W_b + d_bc W_a) for dt = 1 (issue #15).
    # The error of the truncated series falls like 1/sqrt(p).
    p = 50
    key = jax.random.PRNGKey(0)
    sample = pychastic.vectorized_I_generation.get_wiener_integrals(
        key, scheme="wagner_platen", steps=2 ** 12, noise_terms=3, p=p
    )
    w = sample["d_w"]
    www = sample["d_www"]
    delta = np.eye(3)

    for a, b, c in [(0, 0, 0), (0, 0, 1), (0, 1, 2)]:
        symmetric = sum(
            www[:, i, j, k] for (i, j, k) in itertools.permutations((a, b, c))
        )
        exact = (
            w[:, a] * w[:, b] * w[:, c]
            - delta[a, b] * w[:, c]
            - delta[a, c] * w[:, b]
            - delta[b, c] * w[:, a]
        )
        rms = float(jnp.sqrt(jnp.mean((symmetric - exact) ** 2)))
        assert rms < 0.25, f"indices {(a, b, c)}: rms {rms:.3f}"


if __name__ == "__main__":
    test_integral_generation_euler()
    test_integral_generation_wagner_platen_1d()
    test_integral_generation_wagner_platen()


#     tested_integrals = [[1],[2],[0],[1,1],[1,2],[1,0],[2,0],[0,1],[0,2],[1,1,1]]
