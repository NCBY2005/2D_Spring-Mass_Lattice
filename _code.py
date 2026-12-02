import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.collections import LineCollection
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
import ipywidgets as widgets
import matplotlib.animation as animation
from IPython.display import display, HTML

# Font: Soft

##########################################################################
                                                  
# ,--.   ,--.,--.                       ,--.        
#  \  `.'  / `--' ,---. ,--.,--. ,--,--.|  | ,---.  
#   \     /  ,--.(  .-' |  ||  |' ,-.  ||  |(  .-'  
#    \   /   |  |.-'  `)'  ''  '\ '-'  ||  |.-'  `) 
#     `-'    `--'`----'  `----'  `--`--'`--'`----'  
                                                
##########################################################################

def draw_spring(ax, p1, p2, coils=8, width=0.08):
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    d = p2 - p1
    length = np.linalg.norm(d)

    if length == 0:
        return

    direction = d / length
    normal = np.array([-direction[1], direction[0]])

    t = np.linspace(0, 1, 2 * coils + 3)

    offset = np.zeros(len(t))
    offset[1:-1] = width * (-1.0)**np.arange(len(t)-2)

    points = (
        p1[None, :]
        + t[:, None] * d[None, :]
        + offset[:, None] * normal[None, :]
    )

    ax.plot(points[:, 0], points[:, 1],
            color="gray", linewidth=1.2)


def draw_lattice(Nx, Ny, a=1, boundary="fixed",
                 ux=None, uy=None):

    fig, ax = plt.subplots(figsize=(7, 7))

    # Equilibrium positions
    X, Y = np.meshgrid(
        np.arange(Nx) * a,
        np.arange(Ny) * a,
        indexing="ij"
    )

    # Displacements from equilibrium
    if ux is None:
        ux = np.zeros((Nx, Ny))

    if uy is None:
        uy = np.zeros((Nx, Ny))

    # Actual particle positions
    X = X + ux
    Y = Y + uy

    # Nearest-neighbor springs
    for i in range(Nx):
        for j in range(Ny):

            p = (X[i, j], Y[i, j])

            # Horizontal spring
            if i < Nx - 1:
                draw_spring(
                    ax, p,
                    (X[i+1, j], Y[i+1, j])
                )

            # Vertical spring
            if j < Ny - 1:
                draw_spring(
                    ax, p,
                    (X[i, j+1], Y[i, j+1])
                )

    # Fixed boundary springs
    if boundary == "fixed":

        for j in range(Ny):
            draw_spring(
                ax, (-a, j*a),
                (X[0, j], Y[0, j])
            )

            draw_spring(
                ax, (X[-1, j], Y[-1, j]),
                (Nx*a, j*a)
            )

        for i in range(Nx):
            draw_spring(
                ax, (i*a, -a),
                (X[i, 0], Y[i, 0])
            )

            draw_spring(
                ax, (X[i, -1], Y[i, -1]),
                (i*a, Ny*a)
            )

        # Rigid walls
        walls = plt.Rectangle(
            (-a, -a),
            (Nx+1)*a,
            (Ny+1)*a,
            fill=False,
            color="black",
            linewidth=3
        )

        ax.add_patch(walls)

    # Draw particles
    ax.scatter(
        X, Y, s=100,
        color="royalblue",
        edgecolors="black",
        zorder=5
    )

    ax.set_aspect("equal")
    ax.set_title(f"{Nx} × {Ny} Harmonic Lattice")
    ax.axis("off")
    plt.show()


def plot_potential_field(ux, uy, k):

    Ex = 0.5 * k * np.diff(ux, axis=0)**2
    Ey = 0.5 * k * np.diff(uy, axis=1)**2

    # Local potential energy
    V = np.zeros_like(ux, dtype=float)

    V[:-1, :] += Ex / 2
    V[1:, :]  += Ex / 2
    V[:, :-1] += Ey / 2
    V[:, 1:]  += Ey / 2

    X, Y = np.indices(ux.shape)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(X, Y, V, cmap="jet",
                           edgecolor="black")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Potential Energy")
    ax.set_title("Potential Energy Distribution")

    fig.colorbar(surf, ax=ax, shrink=0.6)

    plt.show()


def plot_eff_potential_field(k):
    a = 1  # Equilibrium lattice spacing

    x = np.linspace(-a/2, (3-0.5)*a, 100)
    y = np.linspace(-a/2, (3-0.5)*a, 100)

    X, Y = np.meshgrid(x, y)

    # Nearest equilibrium lattice site
    I = np.clip(np.round(X/a), 0, 3-1).astype(int)
    J = np.clip(np.round(Y/a), 0, 3-1).astype(int)

    # Displacements from equilibrium
    Ux = X - I*a
    Uy = Y - J*a

    # Number of connected springs in each direction
    nx = (I > 0).astype(int) + (I < 3-1).astype(int)
    ny = (J > 0).astype(int) + (J < 3-1).astype(int)

    # Effective potential with frozen neighbors
    V = 0.5*k*(nx*Ux**2 + ny*Uy**2)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X, Y, V,
        cmap="jet",
        edgecolor="black",
        linewidth=0.1,
        rcount=150,
        ccount=150
    )

    # Particles at equilibrium
    Xp, Yp = np.meshgrid(np.arange(3)*a, np.arange(3)*a)

    ax.scatter(Xp, Yp, np.zeros_like(Xp), color="black", s=30)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("V(x,y)")
    ax.set_title("Effective Potential Landscape at Equilibrium for a 3 x 3 Lattice")

    fig.colorbar(surf, ax=ax, shrink=0.6)
    plt.show()


def draw_solution(sol, positions, a):

    fig, ax = plt.subplots(figsize=(7, 7))

    def get_bonds(R):
        horizontal = np.stack(
            [R[:-1, :, :], R[1:, :, :]], axis=-2
        ).reshape(-1, 2, 2)

        vertical = np.stack(
            [R[:, :-1, :], R[:, 1:, :]], axis=-2
        ).reshape(-1, 2, 2)

        return np.concatenate([horizontal, vertical])

    # Initial particle positions
    R0 = positions[0]

    # Draw particles
    particles = ax.scatter(
        R0[..., 0], R0[..., 1],
        s=60, color="royalblue", zorder=3
    )

    # Draw nearest-neighbor bonds
    springs = LineCollection(
        get_bonds(R0),
        colors="gray",
        linewidths=1.5
    )

    ax.add_collection(springs)

    # Set plot boundaries
    ax.set_xlim(
        positions[..., 0].min()-a,
        positions[..., 0].max()+a
    )

    ax.set_ylim(
        positions[..., 1].min()-a,
        positions[..., 1].max()+a
    )

    ax.set_aspect("equal")
    ax.set_title(f"Time = {sol.t[0]:.2f}")

    # Update animation frame
    def draw_frame(frame):

        Rt = positions[frame]

        particles.set_offsets(Rt.reshape(-1, 2))
        springs.set_segments(get_bonds(Rt))

        ax.set_title(f"Time = {sol.t[frame]:.2f}")

        return particles, springs

    # Generate animation
    anim = animation.FuncAnimation(
        fig,
        draw_frame,
        frames=len(sol.t),
        interval=20,
        blit=False
    )

    # Prevent duplicate static figure
    plt.close(fig)

    return HTML(anim.to_jshtml())


###########################################################################################################

class LagrangianLattice:
    def __init__(self, Nx, Ny, m=1., k=1., a=1.):
        if Nx < 1 or Ny < 1 or min(m, k, a) <= 0:
            raise ValueError('Lattice dimensions and physical parameters must be positive.')
        self.Nx, self.Ny = Nx, Ny
        self.N = Nx * Ny
        self.ndof = 2 * self.N
        self.m, self.k, self.a = m, k, a
        X, Y = np.meshgrid(np.arange(Nx)*a, np.arange(Ny)*a, indexing='ij')
        self.R_eq = np.stack([X, Y], axis=-1).astype(float)
        self.M = m * np.eye(self.ndof)
        sites = np.arange(self.N).reshape(Nx, Ny)
        # Every undirected bond occurs once. No boundary anchors.
        self.alpha = np.concatenate([sites[:-1,:].ravel(), sites[:,:-1].ravel()])
        self.beta = np.concatenate([sites[1:,:].ravel(), sites[:,1:].ravel()])
        self.q_eq = np.zeros(self.ndof)

    def positions(self, q):
        q = np.asarray(q)
        return self.R_eq + q.reshape(*q.shape[:-1], self.Nx, self.Ny, 2)

    def bonds(self, q):
        r = self.positions(q).reshape(self.N, 2)
        return r[self.beta] - r[self.alpha]

    def kinetic_energy(self, qdot):
        return 0.5 * qdot @ self.M @ qdot

    def bond_energies(self, q):
        lengths = np.linalg.norm(self.bonds(q), axis=1)
        return 0.5 * self.k * (lengths - self.a)**2

    def potential_energy(self, q):
        return self.bond_energies(q).sum()

    def lagrangian(self, q, qdot):
        return self.kinetic_energy(qdot) - self.potential_energy(q)

    def energy(self, q, qdot):
        return self.kinetic_energy(qdot) + self.potential_energy(q)

    def _bond_geometry(self, q):
        d = self.bonds(q)
        l = np.linalg.norm(d, axis=1)
        if np.any(l <= 1e-12 * self.a):
            raise ValueError('A spring has nearly zero length; its direction is undefined.')
        return l, d / l[:, None]

    def potential_gradient(self, q):
        """Analytic gradient of U, not an independently specified force law."""
        l, n = self._bond_geometry(q)
        g_bond = self.k * (l - self.a)[:, None] * n
        g = np.zeros((self.N, 2))
        np.add.at(g, self.alpha, -g_bond)
        np.add.at(g, self.beta, g_bond)
        return g.ravel()

    def generalized_force(self, q):
        return -self.potential_gradient(q)

    def stiffness_matrix(self, q=None):
        """Exact Hessian of U at any nonsingular configuration."""
        if q is None:
            q = self.q_eq
        l, n = self._bond_geometry(q)
        nn = n[:, :, None] * n[:, None, :]
        H = self.k * (nn + (1 - self.a/l)[:,None,None] * (np.eye(2)-nn))
        K = np.zeros((self.ndof, self.ndof))
        for alpha, beta, h in zip(self.alpha, self.beta, H):
            A, B = slice(2*alpha, 2*alpha+2), slice(2*beta, 2*beta+2)
            K[A,A] += h
            K[B,B] += h
            K[A,B] -= h
            K[B,A] -= h
        return K

    def equations_of_motion(self, t, state):
        q, qdot = state.reshape(2, self.ndof)
        # M = m I, so solving M qddot = -grad U reduces to division by m.
        qddot = -self.potential_gradient(q) / self.m
        return np.concatenate([qdot, qddot])

    def solve(self, q0, qdot0=None, t_span=(0,20), frames=500, linear=False):
        q0 = np.asarray(q0, dtype=float).reshape(self.ndof)
        qdot0 = np.zeros_like(q0) if qdot0 is None else np.asarray(qdot0, dtype=float).reshape(self.ndof)
        rhs = self.equations_of_motion
        if linear:
            K = self.stiffness_matrix()
            def rhs(t, state):
                q, qdot = state.reshape(2, self.ndof)
                return np.concatenate([qdot, -(K @ q)/self.m])
        sol = solve_ivp(rhs, t_span, np.concatenate([q0, qdot0]),
                        t_eval=np.linspace(*t_span, frames), rtol=1e-9, atol=1e-11)
        if not sol.success:
            raise RuntimeError(sol.message)
        q, qdot = np.split(sol.y.T, 2, axis=1)
        return sol, q, qdot

    def normal_modes(self):
        """Return squared frequencies, frequencies, mass-normalized eigenvectors."""
        eigenvalues, eigenvectors = eigh(self.stiffness_matrix(), self.M)
        tol = 100 * np.finfo(float).eps * max(1., np.max(np.abs(eigenvalues)))
        if np.any(eigenvalues < -tol):
            raise ValueError('Negative squared frequencies: unstable equilibrium.')
        eigenvalues[np.abs(eigenvalues) <= tol] = 0.
        return eigenvalues, np.sqrt(eigenvalues), eigenvectors

    def local_potential_energy(self, q):
        """Split each bond's energy equally between its two endpoints."""
        e = self.bond_energies(q)
        local = np.zeros(self.N)
        np.add.at(local, self.alpha, e/2)
        np.add.at(local, self.beta, e/2)
        return local.reshape(self.Nx, self.Ny)

    def frozen_neighbor_potential(self, site, dx, dy):
        """Energy cost for moving one site while every other site stays at equilibrium."""
        i,j = site
        if not (0 <= i < self.Nx and 0 <= j < self.Ny):
            raise IndexError('Site outside lattice.')
        dx, dy = np.broadcast_arrays(dx, dy)
        value = np.zeros_like(dx, dtype=float)
        for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
            if 0 <= i+di < self.Nx and 0 <= j+dj < self.Ny:
                length = np.hypot(di*self.a-dx, dj*self.a-dy)
                value += 0.5*self.k*(length-self.a)**2
        return value

    def plot_potential_field(self, q):
        X,Y = self.R_eq[...,0], self.R_eq[...,1]
        fig, ax = plt.subplots(figsize=(8,6), subplot_kw={'projection':'3d'})
        s = ax.plot_surface(X,Y,self.local_potential_energy(q),cmap='jet',edgecolor='black')
        ax.set(xlabel='Equilibrium x', ylabel='Equilibrium y', zlabel='Local energy', title='Potential energy distribution')
        fig.colorbar(s, ax=ax, shrink=.6)
        plt.show()

    def plot_eff_potential_field(self):
        """Piecewise frozen-neighbor energy, plotted in the lattice plane."""
        x = np.linspace(-self.a/2,(self.Nx-.5)*self.a,150)
        y = np.linspace(-self.a/2,(self.Ny-.5)*self.a,150)
        X,Y = np.meshgrid(x,y,indexing='ij')
        I = np.clip(np.rint(X/self.a).astype(int),0,self.Nx-1)
        J = np.clip(np.rint(Y/self.a).astype(int),0,self.Ny-1)
        U = np.zeros_like(X)
        for i in range(self.Nx):
            for j in range(self.Ny):
                mask = (I==i)&(J==j)
                U[mask] = self.frozen_neighbor_potential((i,j),X[mask]-i*self.a,Y[mask]-j*self.a)
        fig, ax = plt.subplots(figsize=(10,7),subplot_kw={'projection':'3d'})
        s = ax.plot_surface(X,Y,U,cmap='jet',linewidth=0)
        ax.scatter(self.R_eq[...,0],self.R_eq[...,1],np.zeros((self.Nx,self.Ny)),color='black',s=20)
        ax.set(xlabel='x',ylabel='y',zlabel='Energy cost',title='Frozen-neighbor potential (piecewise by nearest site)')
        fig.colorbar(s,ax=ax,shrink=.6)
        plt.show()

    def draw_mode(self, mode, amplitude=.3):
        u = np.asarray(mode).reshape(self.Nx,self.Ny,2)
        scale = np.max(np.linalg.norm(u,axis=-1))
        if scale == 0:
            raise ValueError('Cannot draw a zero vector.')
        u = amplitude*u/scale
        fig,ax = plt.subplots(figsize=(6,6))
        X,Y = self.R_eq[...,0],self.R_eq[...,1]
        ax.scatter(X,Y,color='black',s=15)
        ax.quiver(X,Y,u[...,0],u[...,1],angles='xy',scale_units='xy',scale=1,color='royalblue')
        ax.set_aspect('equal'); ax.set_title('Normal-mode displacement pattern')
        ax.set_xlim(-self.a,(self.Nx)*self.a); ax.set_ylim(-self.a,self.Ny*self.a)
        plt.show()
