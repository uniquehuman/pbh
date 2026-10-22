/* PBHVlasov example for GRTeclyn (pbhgr project, stage 2).
 * Collisionless particles (Vlasov matter) on the AMReX particle infrastructure.
 *   per particle (AoS reals): m (rest mass, comoving weight), u_1 u_2 u_3 (covariant spatial 4-velocity),
 *                             x0 y0 z0 u01 u02 u03 (saved state for the midpoint step), Gamma
 *   SoA reals: NFLD = 44 interpolated grid fields (lapse, shift(3), chi, h~(6) and their 3 derivatives each)
 * deposit(): rho = sum m Gamma W / (sqrt(gamma) dV), S_i = sum m u_i W / (sqrt(gamma) dV),
 *            S_ij = sum m u_i u_j W / (Gamma sqrt(gamma) dV)   (CIC kernel W, normal-observer densities)
 * push():    dx^i/dt = alpha gamma^{ij} u_j / Gamma - beta^i
 *            du_i/dt = -Gamma d_i alpha + u_j d_i beta^j - (alpha / 2 Gamma) u_j u_k d_i gamma^{jk}
 *            (Hamilton's equations of H = alpha Gamma - beta^j u_j, Gamma = sqrt(1 + gamma^{jk} u_j u_k))
 *            (midpoint RK2; the fields are interpolated linearly from a MultiFab of values and derivatives) */
#ifndef VLASOVPARTICLES_HPP_
#define VLASOVPARTICLES_HPP_

#include <AMReX_MultiFab.H>
#include <cstdint>
#include <AMReX_ParticleInterpolators.H>
#include <AMReX_ParticleMesh.H>
#include <AMReX_AmrParGDB.H>
#include <AMReX_AmrParticles.H> // provides ParticleContainer::AssignDensity (multilevel)
#include <AMReX_Particles.H>

#include "FourthOrderDerivatives.hpp"
#include "GRAmr.hpp"
#include "StateVariables.hpp"

namespace VlasovIdx
{
// AoS real components: 10 deposit slots first (AMReX AssignDensity uses rdata(0) as the mass and deposits
// rdata(0)*rdata(k) for k = 1..9), then the particle state
enum
{
    dep0 = 0, // = m Gamma (the "mass" of the deposit); dep1..dep9 = w_k / (m Gamma) with w_k = m u_i, m u_i u_j / Gamma
    m = 10, u1, u2, u3, px0, py0, pz0, u01, u02, u03, Gamma,
    tau, // proper time along the particle worldline (d tau = alpha dt / Gamma), initialised to pbh_vlasov.tau0
    NAOS
};
constexpr int NDEP = 10;
// interpolated field layout (per-particle local array inside the push): value then d/dx, d/dy, d/dz for each of
// the 11 metric fields
constexpr int NMET = 11;      // lapse, shift1..3, chi, h11 h12 h13 h22 h23 h33
constexpr int NFLD = 4 * NMET; // 44
constexpr int f_lapse = 0, f_shift = 1, f_chi = 4, f_h = 5;
} // namespace VlasovIdx

class VlasovParticles : public amrex::ParticleContainer<VlasovIdx::NAOS, 0, 0, 0>
{
  public:
    using PC = amrex::ParticleContainer<VlasovIdx::NAOS, 0, 0, 0>;
    using ParticleType = PC::ParticleType;

    VlasovParticles() = default;
    void setup(GRAmr *a_gr_amr)
    {
        this->Define(static_cast<amrex::ParGDBBase *>(a_gr_amr->GetParGDB()));
        this->reserveData();
        this->resizeData();
    }

    //! lattice buffer: level-l particles extend this many level-l cells beyond the level-l grids, so that both
    //! sides of a coarse–fine interface carry particles of the same mass
    void set_lattice_buffer(int n) { m_lattice_buffer = n; }
    //! build the lattice for a hierarchy of this many levels even if fewer exist now (0 = the existing hierarchy)
    void set_lattice_levels(int n) { m_lattice_levels = n; }

    //! uniform lattice created on level 0 over the whole domain with n_per_dir * 2^l particles per direction in
    //! every level-0 cell covered by level l (so that each level has n_per_dir^3 particles per own cell),
    //! mass = rho * dV_fine / n_per_dir^3 and u_i = 0 (FLRW dust); particles are then redistributed to their levels
    void init_uniform(const amrex::Geometry &geom, amrex::Real rho, int n_per_dir);

    //! spherical tabulated data: rho(r) (normal-observer density) and radial u_r(r) about the box centre,
    //! particles on a uniform lattice with mass = rho(r_p) sqrt(gamma) dV / nppc (sqrt(gamma) from chi(r))
    void init_from_table(const amrex::Geometry &geom, const std::vector<amrex::Real> &r_tab,
                         const std::vector<amrex::Real> &rho_tab, const std::vector<amrex::Real> &ur_tab,
                         const std::vector<amrex::Real> &chi_tab, int n_per_dir,
                         const std::vector<amrex::Real> &sr_tab = {}, const std::vector<amrex::Real> &st_tab = {},
                         amrex::Real sigma = 0.0, std::uint64_t seed = 12345);
    //! warm start: sigma is the 1D dispersion at injection, sr_tab/st_tab the radial/tangential ratios
    //! sigma(t_0)/sigma (table columns 7-8); velocities are a balanced set per lattice cell (see unit_velocity)

    //! bare lattice: positions only, the coordinate sub-cell volume is parked in rdata(m) until set_from_fields()
    void init_lattice(const amrex::Geometry &geom, int n_per_dir);
    //! cold particles from grid fields on level lev (1 ghost cell; components E, J_1..3, chi, h11 h12 h13 h22 h23
    //! h33, CIC-interpolated): v_i = J_i / E, Gamma = (1 - gamma^{ij} v_i v_j)^{-1/2}, u_i = Gamma v_i,
    //! m = E sqrt(gamma) dV / Gamma
    void set_from_fields(int lev, const amrex::MultiFab &fld, const amrex::Geometry &geom);
    //! multiply the rest mass by corr(0) and add corr(1..3) to u_i (CIC-interpolated, 1 ghost cell): matches the
    //! deposited sources to the constraint-satisfying ones at the initial time
    void apply_correction(int lev, const amrex::MultiFab &corr, const amrex::Geometry &geom);
    //! deposit rho_p, S_i, S_ij on level lev (own particles + ghost copies of level lev-1 particles near the grids
    //! + copies of level lev+1 particles near their boundary, so that coarse-fine interfaces are consistent) into
    //! the matter components of a_states[lev]; a_states/a_geoms indexed by level
    void deposit_level(int lev, const amrex::Vector<amrex::MultiFab *> &a_states, const amrex::Vector<amrex::Geometry> &a_geoms);

    //! deposit every level and average the covered coarse cells down (initialisation / regrid)
    void deposit_all(const amrex::Vector<amrex::MultiFab *> &a_states, const amrex::Vector<amrex::Geometry> &a_geoms);

    //! midpoint RK2 push of the level-lev particles by dt; fields and first derivatives are interpolated
    //! linearly from a ghost-filled state inside the push (no per-particle storage)
    void push(int lev, amrex::Real dt, const amrex::MultiFab &a_state_gh, const amrex::Geometry &geom);

    //! update Gamma of the level-lev particles from the current metric (needed before a deposit after a regrid)
    void update_gamma(int lev, const amrex::MultiFab &a_state_gh, const amrex::Geometry &geom);

    //! checkpoint / restart of the particle data (AMReX binary format in the checkpoint directory)
    void write_checkpoint(const std::string &a_dir) const { this->Checkpoint(a_dir, "vlasov_particles"); }
    void read_checkpoint(const std::string &a_dir) { this->Restart(a_dir, "vlasov_particles"); }

    //! total rest mass over all levels (diagnostics)
    amrex::Real total_mass(int lev);
    //! excision of the black-hole interior: the particles inside |x - c| < r on every level are invalidated and
    //! removed (Redistribute); returns their number and rest mass (MPI-reduced)
    struct excise_t
    {
        long n{0};
        double mass{0.0};
    };
    excise_t excise(const amrex::Real *center, amrex::Real r);
    //! proper-time statistics of the particles in the spherical shell r_lo <= |x - c| < r_hi (all levels, MPI-reduced):
    //! count, rest mass, mass-weighted mean tau and Gamma, min/max tau
    struct tau_stats_t
    {
        long n{0};
        double mass{0.0}, tau_mean{0.0}, gamma_mean{0.0}, tau_min{0.0}, tau_max{0.0};
    };
    tau_stats_t tau_in_shell(const amrex::Real *center, amrex::Real r_lo, amrex::Real r_hi);
    void set_tau0(amrex::Real t) { m_tau0 = t; }
    //! radial profile (bins of width dr about center, all levels, MPI-reduced): count, rest mass, sum m tau, sum m Gamma
    void tau_profile(const amrex::Real *center, amrex::Real dr, int nbins, std::vector<double> &n, std::vector<double> &mass,
                     std::vector<double> &mtau, std::vector<double> &mgamma);

    void set_verbose_deposit(bool v) { m_verbose_deposit = v; }
    //! push diagnostics accumulated since the last reset (all levels, MPI-reduced): largest displacement in cells,
    //! particles whose interpolation stencil was clamped to the box, whose displacement was capped, and which were
    //! frozen for a step because the fields or the rhs at their position were not finite
    struct push_diag_t
    {
        double max_disp_cells{0.0};
        long n_clamped{0}, n_capped{0}, n_frozen{0};
    };
    const push_diag_t &push_diag() const { return m_push_diag; }
    void reset_push_diag() { m_push_diag = push_diag_t{}; }
    void set_max_disp_cells(double v) { m_max_disp_cells = v; }
    void set_deposit_options(bool ghosts, bool fine_to_coarse, bool virtuals)
    {
        m_dep_ghosts = ghosts; m_dep_fine_to_coarse = fine_to_coarse; m_dep_virtuals = virtuals;
    }

  private:
    int m_lattice_buffer{4};
    int m_lattice_levels{0};
    bool m_verbose_deposit{false};
    bool m_dep_ghosts{true}, m_dep_fine_to_coarse{false}, m_dep_virtuals{true};
    push_diag_t m_push_diag;
    amrex::Real m_tau0{0.0};
    double m_max_disp_cells{0.8}; // cap on the displacement per push, in cells of the particle's level
};

#endif /* VLASOVPARTICLES_HPP_ */
