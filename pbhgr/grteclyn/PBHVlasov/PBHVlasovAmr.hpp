/* PBHVlasov example for GRTeclyn (pbhgr project). GRAmr with the particle container and line interpolators. */
#ifndef PBHVLASOVAMR_HPP_
#define PBHVLASOVAMR_HPP_

#include "GRAmr.hpp"
#include "ParticleInterpolator.hpp"
#include "VlasovParticles.hpp"
#include <AMReX_MultiFabUtil.H>

class PBHVlasovAmr : public GRAmr
{
  public:
    VlasovParticles particles;
    bool particles_ready{false};
    amrex::Vector<amrex::MultiFab *> states(int state_index)
    {
        amrex::Vector<amrex::MultiFab *> v;
        for (int lev = 0; lev <= finestLevel(); ++lev)
            v.push_back(&getLevel(lev).get_new_data(state_index));
        return v;
    }
    amrex::Vector<amrex::Geometry> geoms()
    {
        amrex::Vector<amrex::Geometry> v;
        for (int lev = 0; lev <= finestLevel(); ++lev)
            v.push_back(getLevel(lev).Geom());
        return v;
    }
    //! deposit every level (initialisation / regrid) with the covered coarse cells averaged down
    void deposit_all_levels(int state_index) { particles.deposit_all(states(state_index), geoms()); }
    //! deposit one level (after its particle push)
    void deposit_one_level(int lev, int state_index) { particles.deposit_level(lev, states(state_index), geoms()); }
    // last apparent-horizon result (for the guess radius of the next search)
    double ah_last_radius{-1.0};
    // 1 / sqrt(max chi on level 0): inverse coordinate light speed of the far field (expansion-aware time step)
    amrex::Real dt_scale{1.0};
    void average_down_sources(int state_index)
    {
        for (int lev = finestLevel(); lev >= 1; --lev)
            amrex::average_down(getLevel(lev).get_new_data(state_index), getLevel(lev - 1).get_new_data(state_index),
                                getLevel(lev).Geom(), getLevel(lev - 1).Geom(), c_rho_p, 10, refRatio(lev - 1));
    }
    // false while pbh_vlasov.gauge_on_time has not been reached: geodesic slicing (lapse 1, shift 0)
    bool gauge_active{true};
    amrex::Real K_far_time{0.0}; // time at which K_far was measured (it is extrapolated as dust FLRW inside a step)
    amrex::Real K_far{0.0}; // far-field K for PBHGaugeTeclyn, updated every coarse step // set once the container is defined and populated (post_init)
    ParticleInterpolator<1> rho_interpolator;
    ParticleInterpolator<1> chi_interpolator;
    ParticleInterpolator<1> K_interpolator;
    ParticleInterpolator<1> lapse_interpolator;
    ParticleInterpolator<14> theta_interpolator; // chi, h~_ij, K, A~_ij along the rays
    ParticleInterpolator<35> sphere_interpolator; // the same plus d_k chi, d_k h~_ij on the coordinate spheres
    double ah_ray_radius{-1.0};                  // horizon radius from the ray diagnostic (-1 = none)
    double ah_sphere_r_in{-1.0};                 // largest all-trapped coordinate sphere (sphere diagnostic; -1 = none)
    // excision of the black-hole interior (pbh_vlasov.excision_frac): radius (0 = none, never shrinks) and the
    // particles removed inside it so far
    double excision_radius{0.0};
    long excised_n{0};
    double excised_mass{0.0};

    explicit PBHVlasovAmr(amrex::LevelBld *a_level_bld) : GRAmr(a_level_bld) {}

    // the interpolators are tied to the level structure: after a regrid that adds levels (late level addition,
    // pbh_vlasov.lattice_levels) they are set up again and their query particles rebuilt on the next use
    bool refresh_interpolators{false};
    void setup_interpolators()
    {
        rho_interpolator.setup(this);
        chi_interpolator.setup(this);
        K_interpolator.setup(this);
        lapse_interpolator.setup(this);
        theta_interpolator.setup(this);
        sphere_interpolator.setup(this);
    }
    void init(amrex::Real a_start_time, amrex::Real a_stop_time) override
    {
        GRAmr::init(a_start_time, a_stop_time);
        setup_interpolators();
    }
};

#endif /* PBHVLASOVAMR_HPP_ */
