import numpy as np
from scipy.integrate import quad


def burgers_exact(X, T, NU, eps=0.0, N_modes=200):
    """
    Exact Cole-Hopf solution of viscous Burgers equation

        u_t + u*u_x = NU*u_xx

    on

        -1 < x < 1
        0 < t <= 1

    with

        u(x,0) = sin(pi*x) + eps*sin(pi*x)^2

        u(-1,t) = u(1,t) = 0

    Parameters
    ----------
    X : numpy.ndarray
        Spatial coordinates.
    T : numpy.ndarray
        Time coordinates.
    NU : float
        Viscosity.
    eps : float
        Perturbation amplitude.
    N_modes : int
        Number of cosine modes.

    Returns
    -------
    u : numpy.ndarray
        Exact Burgers solution.
    """

    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)

    # ---------------------------------------------------------
    # Initial Cole-Hopf function
    #
    # phi(x,0) = exp[-F(x)/(2*NU)]
    #
    # F(x) = integral_{-1}^x u0(s) ds
    # ---------------------------------------------------------

    def phi0(x):

        F = (
            (1.0 - np.cos(np.pi * x)) / np.pi
            + eps * (
                (x + 1.0) / 2.0
                - np.sin(2.0 * np.pi * x)
                / (4.0 * np.pi)
            )
        )

        return np.exp(
            -F / (2.0 * NU)
        )

    # ---------------------------------------------------------
    # Cosine expansion on [-1,1]
    #
    # phi(x,t) =
    #     A0
    #     + sum An exp(-NU*(n*pi/2)^2*t)
    #             cos(n*pi*(x+1)/2)
    #
    # For [-1,1]:
    #
    # A0 = 1/2 integral phi0 dx
    # An = integral phi0*cos(...) dx
    # ---------------------------------------------------------

    A = np.zeros(N_modes + 1)

    # Constant mode
    A[0] = 0.5 * quad(
        phi0,
        -1.0,
        1.0,
        epsabs=1e-12,
        epsrel=1e-12
    )[0]

    # Higher modes
    for n in range(1, N_modes + 1):

        A[n] = quad(
            lambda x: (
                phi0(x)
                * np.cos(
                    n * np.pi * (x + 1.0) / 2.0
                )
            ),
            -1.0,
            1.0,
            epsabs=1e-12,
            epsrel=1e-12
        )[0]

    # ---------------------------------------------------------
    # Evaluate phi and phi_x
    # ---------------------------------------------------------

    phi = A[0] * np.ones_like(X)
    phi_x = np.zeros_like(X)

    for n in range(1, N_modes + 1):

        k = n * np.pi / 2.0

        decay = np.exp(
            -NU * k**2 * T
        )

        mode = np.cos(
            k * (X + 1.0)
        )

        phi += (
            A[n]
            * decay
            * mode
        )

        phi_x += (
            -A[n]
            * k
            * decay
            * np.sin(
                k * (X + 1.0)
            )
        )

    # ---------------------------------------------------------
    # Cole-Hopf transformation
    #
    # u = -2*NU*phi_x/phi
    # ---------------------------------------------------------

    u = -2.0 * NU * phi_x / phi

    return u