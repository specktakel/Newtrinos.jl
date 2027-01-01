module double_chooz

using DataFrames
using CSV
using Distributions
using Statistics
using BAT
using CairoMakie
using Logging
using Interpolations
using LinearAlgebra
import ValueShapes
using DelimitedFiles
using OrderedCollections
using StructArrays
using ArraysOfArrays
using FileIO
import YAML
using Dates
import ..Newtrinos

const RHO = 2.5          # g/cm³
const YE = 0.5

@kwdef struct DOUBLE_CHOOZ <: Newtrinos.Experiment
    physics::NamedTuple
    params::NamedTuple
    priors::NamedTuple
    assets::NamedTuple
    forward_model::Function
    plot::Function
end

function default_physics()
    osc = Newtrinos.osc.configure(Newtrinos.osc.OscillationConfig())
    xsec = Newtrinos.ibd_xsec.configure(Newtrinos.ibd_xsec.StrumiaVissani())
    flux = Newtrinos.dayabay_flux.configure(Newtrinos.dayabay_flux.ReactorFluxConfig(average=true, overwrite_fission_fractions=[0.52, 0.087, 0.333, 0.06]))
    (; osc, xsec, flux)
end


"""
    configure(physics=default_physics(); datadir = @__DIR__)

Configure double_chooz. Use `detectors` to restrict the analysis to use only the near detector (:ND) or the far detector (:FD).
Defaults to all detectors (:all). `no_osc` overwrites this option and uses the far detector's prediction
without oscillations as data, `best_osc` uses the best-fitting model prediction with oscillations as data.
"""
function configure(physics=default_physics(); datadir = @__DIR__)
    @info "Configuring Double Chooz"
    physics = (;physics.osc, physics.xsec, physics.flux)
    assets = get_assets(;datadir=datadir)
    return DOUBLE_CHOOZ(
        physics = physics,
        params = get_params(),
        priors = get_priors(),
        assets = assets,
        forward_model = get_forward_model(physics, assets),
        plot = get_plot(physics, assets),
    )
end

function get_params()

    # detector efficiencies, from `Search for light sterile neutrinos with the Double Chooz experiment`,
    # PhD thesis by Denise Hellwig, Table 3.3; assume uncorrelated errors
    # TODO: in case one pulls above 100%, move to two univariate normals and truncate
    ND_eff = 0.7448 * 1.0 * 0.9686 * 0.9993 * 0.9999 * 0.9999 * 0.9988 * 0.9993 * 0.9997 * 0.9996
    FD_eff = 0.9457 * 1.0 * 0.9620 * 0.9995 * 1.00   * 0.9994 * 0.9947 * 0.9985 * 0.9990 * 0.9992
    # multiply by MCNOrm
    ND_eff *= 0.9114
    FD_eff *= 0.7016
    double_chooz_efficiency = [ND_eff, FD_eff]

    
    # non-equilibrium correction
    file = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_nonequilibrium_correction.yaml"))
    mu = file["parameters"]["nonequilibrium_scale"][1] .* ones(4)
    double_chooz_B1_neq_scale = mu
    double_chooz_B2_neq_scale = mu

    # fission fractions
    data = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_fission_fractions_scale.yaml"), dicttype=OrderedDict{String,Any})
    fraction_scale = data["parameters"]["fission_fractions_scale"]
    isotopes = ["U235", "U238", "Pu239", "Pu241"]
    mu = collect([Float64(fraction_scale[name][1]) for name in isotopes])
    double_chooz_B1_fission_fractions = mu
    double_chooz_B2_fission_fractions = mu

    #spent nuclear fuel
    double_chooz_snf_scale = ones(2)
    # thermal power scale
    double_chooz_thermal_power_scale = ones(2)

    # bg rates [per day]
    double_chooz_acc_rate = [3.066, 4.36]
    double_chooz_fast_n_rate = [44.19, 5.16]
    double_chooz_lihe_rate = [12.05, 3.16]

    # order: E_A (correlated among all data sets), B(ND), B(FD), C(ND), C(FD); assume that the rows of Eq.5.26 are correctly labeled
    # makes sense due to recurring structure of the correlation matrix
    double_chooz_energy_correction = [3e-4, 1.0012, 1.0012, 0.0, 0.0]
    #double_chooz_energy_correction = [0.009, 0.9959, 0., 0.009, 0.9959, 0.]
    double_chooz_eres_ND = [0.0846, 0.0158, 0.0232]
    double_chooz_eres_FD = [0.0792, 0.0166, 0.0231]

    double_chooz_e_scale = ones(2)


    params = (;
        double_chooz_thermal_power_scale,
        double_chooz_acc_rate,
        double_chooz_lihe_rate,
        double_chooz_fast_n_rate,
        double_chooz_snf_scale,
        double_chooz_B1_neq_scale,
        double_chooz_B2_neq_scale,
        double_chooz_B1_fission_fractions,
        double_chooz_B2_fission_fractions,
        double_chooz_efficiency,
        double_chooz_energy_correction,
        double_chooz_eres_ND,
        double_chooz_eres_FD,
        #double_chooz_e_scale,
    )
end

function get_priors()

    ## fission fraction scale
    data = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_fission_fractions_scale.yaml"), dicttype=OrderedDict{String,Any})
    fraction_scale = data["parameters"]["fission_fractions_scale"]
    isotopes = ["U235", "U238", "Pu239", "Pu241"]
    scale = zeros((4, 4))
    for i in 1:4
        for j in 1:4
            scale[i, j] = fraction_scale[isotopes[i]][1] * fraction_scale[isotopes[i]][2] * fraction_scale[isotopes[j]][1] * fraction_scale[isotopes[j]][2] * 0.01 * 0.01   # percent
        end
    end

    mu = collect([Float64(fraction_scale[name][1]) for name in isotopes])
    corr_mat = hcat(data["correlations"]["fission_fractions_scale"]["matrix"]...)

    cov_mat = corr_mat .* scale
    double_chooz_B1_fission_fractions = MvNormal(mu, cov_mat)
    double_chooz_B2_fission_fractions = MvNormal(mu, cov_mat)

    # spent nuclear fuel, assumes correlation within plant, uncorrelated between plants
    # snf correction
    file = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_snf.yaml"))
    snf_mu = Float64(file["parameters"]["snf_scale"][1])
    snf_sigma = snf_mu * Float64(file["parameters"]["snf_scale"][2]) * 0.01   # percent
    double_chooz_snf_scale = MvNormal(ones(2) .* snf_mu, Diagonal(ones(2) .* snf_sigma.^2))

    ## non-equilibrium correction
    file = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_nonequilibrium_correction.yaml"))
    mu = file["parameters"]["nonequilibrium_scale"][1] .* ones(4)
    sigma = mu .* file["parameters"]["nonequilibrium_scale"][2] .* 0.01 # percent

    double_chooz_B1_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    double_chooz_B2_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    
    #PhysRevD.98.012002: energy scale uncertainty is 1%
    double_chooz_energy_scale = Normal(1.0, 0.01)
    # divide the uncorrelated uncertainty by sqrt(2) s.t. combining by adding in quadrature gives the proper error
    unc = 0.0015 / sqrt(2)
    double_chooz_energy_scale_diff = MvNormal(ones(2), Diagonal(ones(2) .* unc^2))

    double_chooz_thermal_power_scale = MvNormal(ones(2), Diagonal(ones(2) .* 0.005^2))
    # bg rates [per day]
    double_chooz_acc_rate = MvNormal([3.066, 4.36], Diagonal([0.006, 0.01].^2))
    double_chooz_fast_n_rate = MvNormal([44.19, 5.16], Diagonal([0.27, 0.27].^2))
    double_chooz_lihe_rate = MvNormal([12.05, 3.16], Diagonal([0.88, 0.17].^2))

    # efficiencies
    ND_eff = 0.7448 * 1.0 * 0.9686 * 0.9993 * 0.9999 * 0.9999 * 0.9988 * 0.9993 * 0.9997 * 0.9996
    FD_eff = 0.9457 * 1.0 * 0.9620 * 0.9995 * 1.00   * 0.9994 * 0.9947 * 0.9985 * 0.9990 * 0.9992
    #ND_eff = 0.9114
    #FD_eff = 0.7016
    ND_eff *= 0.9114
    FD_eff *= 0.7016

    errors = [0.0069, 0.0049]

    corr = [
        [ 1.00 0.742 ]
        [ 0.742 1.00 ]
    ]

    cov_mat = zeros((2, 2))
    for i=1:2, j=1:2
        cov_mat[i, j] = corr[i, j] * errors[i] * errors[j]
    end
    cov = UpperTriangular(cov_mat) + transpose(UpperTriangular(cov_mat)) - Diagonal(cov_mat)

    #double_chooz_efficiency = MvNormal([ND_eff, FD_eff], cov)
    double_chooz_efficiency = MvNormal([ND_eff, FD_eff], Diagonal(errors.^2))

    # Table 4.3, Measurement of the ø₁₃ neutrino mixing angle with the two detectors of the Double Chooz experiment, PhD thesis of Diana Navas Nicolás
    eres_ND = [0.0846, 0.0158, 0.0232]
    eres_FD = [0.0792, 0.0166, 0.0231]
    eres_ND_err = [0.0009, 0.0010, 0.0021]
    eres_FD_err = [0.0017, 0.0011, 0.0035]

    double_chooz_eres_ND = MvNormal(eres_ND, Diagonal(eres_ND_err.^2))
    double_chooz_eres_FD = MvNormal(eres_FD, Diagonal(eres_FD_err.^2))
    

    # order: E_A (correlated among all data sets), B(ND), B(FD), C(ND), C(FD); assume that the rows of Eq.5.26 are correctly labeled
    # makes sense due to recurring structure of the correlation matrix
    mu = [3e-4, 1.0012, 1.0012, 0.0, 0.0]
    errors = [77e-4, 0.0052, 0.0047, 0.0018, 0.0018]
    corr = [
        [  1.00 -0.33 -0.36  0.00  0.00 ]
        [ -0.33  1.00  0.12 -0.79  0.00 ]
        [ -0.36  0.12  1.00  0.00 -0.83 ]
        [  0.00 -0.79  0.00  1.00  0.00 ]
        [  0.00  0.0  -0.83  0.00  1.00 ]
    ]
    #=
    # order: a, b, c per detector: FD ND
    mu = [0.009, 0.9959, 0., 0.009, 0.9959, 0.]
    errors = [0.016, 0.0085, 0.00069, 0.016, 0.0093, 0.00048]

    corr = [
        [ 1.0  -0.76  0.0 1.0   -0.83  0.0 ]
        [-0.76  1.0  -0.05 -0.76   0.63  0.0 ]
        [  0.0  -0.05  1.0 0.0    0.0   0.0 ]
        [   1.0  -0.76  0.0  1.0  -0.83  0.0 ]
        [ -0.83  0.63  0.0 -0.83   1.0 -0.08 ]
        [ 0.0   0.0   0.0 0.0   -0.08  1.0  ]
    ]
    =#
    cov_mat = zeros((5, 5))
    for i=1:5,j=1:5
        cov_mat[i, j] = corr[i, j] * errors[i] * errors[j]
    end
    #cov = UpperTriangular(cov_mat) + transpose(UpperTriangular(cov_mat)) - Diagonal(cov_mat)
    #FileIO.save("e_corr_cov.jld2", Dict("cov"=>cov))
    double_chooz_energy_correction = MvNormal(mu, Diagonal(errors.^2))

    #double_chooz_e_scale = MvNormal(ones(2), Diagonal(ones(2) .* 0.05^2))

    params = (;
        double_chooz_thermal_power_scale,
        double_chooz_acc_rate,
        double_chooz_lihe_rate,
        double_chooz_fast_n_rate,
        double_chooz_snf_scale,
        double_chooz_B1_neq_scale,
        double_chooz_B2_neq_scale,
        double_chooz_B1_fission_fractions,
        double_chooz_B2_fission_fractions,
        double_chooz_efficiency,
        double_chooz_energy_correction,
        double_chooz_eres_ND,
        double_chooz_eres_FD,
        #double_chooz_e_scale,
    )
end


function get_assets(; datadir = @__DIR__)
    @info "Loading double_chooz data"


    # FD-I: 2011 to ~2015
    # ND/FD-II: ~2015-2018
    

    # livetime in days, corrected for deadtime of DAQ, can be used in exposure calculation
    # NB: need to account for single reactor shutdown elsewhere
    livetime_FD_II = 820.52  # days
    livetime_FD_II_off = 22.252
    livetime_ND = 587.19
    livetime_ND_off = 17.23
    livetime_FD_I = 455.25
    livetime_FD_I_off = 7.16

    # time resolved thermal power scale
    # multiply with thermal power and livetime `on`
    ND = CSV.read(joinpath("data", "DoubleChooz_Soldin_FigA.39_ND_reactor_B1_B2.csv"), DataFrame)
    FD = CSV.read(joinpath("data", "DoubleChooz_Soldin_Fig8.6_FD_reactor_B1_B2.csv"), DataFrame);

    ND_j = datetime2julian.(DateTime.(ND[!, 1], dateformat"y-m-d H:M"))
    FD_j = datetime2julian.(DateTime.(FD[!, 1], dateformat"y-m-d H:M"))

    timestamps = sort(unique(vcat(ND_j, FD_j)))
    av_load_B1 = zeros(length(timestamps));
    av_load_B2 = zeros(length(timestamps));

    for (b, power) in enumerate([av_load_B1, av_load_B2])
        for (det, det_time, fac) in zip([ND, FD], [ND_j, FD_j], [1.0, 1/100]) 
            for (c, i) in enumerate(indexin(det_time, timestamps))
                if isnothing(i)
                    continue
                end
                # if power at that time is zero, add
                # elseif power is nonzero, take average of both values
                if iszero(power[i])
                    power[i] = det[c, b + 1] * fac
                else
                    power[i] = (power[i] + det[c, b + 1] * fac) / 2
                end
            end
        end
    end
    _dt = diff(timestamps)

    dt = vcat([_dt[1]], _dt, _dt[end])
    av_dt = (dt[1:end-1] .+ dt[2:end]) ./ 2;

    B12 = av_load_B1 .* av_load_B2 .> 0
    B1 = av_load_B1 .> 0
    B2 = av_load_B2 .> 0
    B1_or_B2 = B1 .|| B2

    n_p_ND = 6.767e29 + 1.580e30 # ±0.020e29, FERMILAB-PUB-22-086-AD
    n_p_FD = 6.739e29 + 1.573e30 # ±0.021e29

    #fine_binning_Edep = collect(LinRange(0, 12, 241))
 
    reactors = DataFrame(
        Reactor = ["B1", "B2"],
        Power_GW_th = [4.270, 4.270],
        Baseline_ND = [469.0, 355.0],
        Baseline_FD = [1115.0, 998.0],
        # Load factors from PRIS, already account for offline time
        load_factor = [av_load_B1, av_load_B2],
    )

    # energy response
    c = CSV.read(joinpath(datadir, "data/DoubleChooz_Soldin_Fig5.1_response_matrix_full.csv"), DataFrame).counts
    R = reshape(c, 500, 500);
    # remove artifacts from figure (dashed line marking energy threshold blocks a bunch of pixels)
    R[:, 1:77] .= 0.0
    colsum = sum(R, dims=1)
    # normalise for redistribution of counts
    energy_response = R ./ ifelse.(colsum .== 0, 1.0, colsum);
    fine_binning_Edep = CSV.read(joinpath(datadir, "data/DoubleChooz_Soldin_Fig5.1_bin_edges.csv"), DataFrame).bin_edge_MeV

    ND = CSV.read(joinpath(datadir, "data", "DoubleChooz_Soldin_Fig7.2_ND_data.csv"), DataFrame)

    observed = Int.(ND[!, 3])
    Elow = convert(Vector{Float64}, ND[!, 1])
    Ehigh = convert(Vector{Float64}, ND[!, 2])
    Ebins = sort(unique(stack((Elow, Ehigh))))

    bin_width = diff(Ebins)

    Ec = (Ebins[1:end-1] .+ Ebins[2:end]) ./ 2

    hist_to_count = bin_width / 0.25

    IBD_observed_ND = Int.(round.(ND[! ,3]))

    FD = CSV.read(joinpath(datadir, "data", "DoubleChooz_Soldin_Fig7.1_FD-II_data.csv"), DataFrame)
    IBD_observed_FD = Int.(round.(FD[!, 3]))

    observed = vcat(IBD_observed_ND, IBD_observed_FD)


    ### backgrounds
    # Lithium Helium
    lihe = CSV.read(joinpath("data", "DoubleChooz_Soldin_Fig8.4b_LiHe_smoothed_template.csv"), DataFrame)
    # restrict energy range to IBD selection
    # shape is used for both ND and FD
    lihe_shape = lihe[1:32, 4]

    # fast neutrino_counts
    fast_n = CSV.read(joinpath("data", "DoubleChooz_Soldin_Fig8.5b_FastN_smoothed_template.csv"), DataFrame)
    fast_n_shape = fast_n[1:32, 5]

    # accidentals
    acc = CSV.read(joinpath("data", "DoubleChooz_Soldin_Fig3.11a_accidental_shapes_FDII_ND.csv"), DataFrame);
    acc_ND = zeros(length(Ebins) - 1);
    acc_FD = zeros(length(Ebins) - 1);
    ND_id = 4
    FD_id = 3
    bins = sort(unique(vcat(acc[!, 1], acc[!, 2])))

    width = diff(bins)
    for (_acc, col) in zip([acc_ND, acc_FD], [ND_id, FD_id])
        _acc[1:28] = acc[1:28, col] .* width[1:28]
        _acc[29:end] .= [sum(acc[i:i+1, col] .* width[i:i+1]) for i=29:2:35]
        #_acc ./= sum(_acc)
    end

    bg_ND = Dict("lihe"=>lihe_shape, "fast_n"=>fast_n_shape, "acc"=>acc_ND)
    bg_FD = Dict("lihe"=>lihe_shape, "fast_n"=>fast_n_shape, "acc"=>acc_FD)

    assets = (;
        reactors,
        Ebins,
        bin_width,
        energy_response,
        Ec,
        livetime_FD_II,
        livetime_ND,
        livetime_FD_II_off,
        livetime_ND_off,
        av_load_B1,
        av_load_B2,
        timestamps,
        av_dt,
        hist_to_count,
        ND_j,
        FD_j,
        B1,
        B12,
        B2,
        B1_or_B2,
        bg_ND,
        bg_FD,
        fine_binning_Edep,
        n_p_ND,
        n_p_FD,
        observed,
    )
end

"""
    eres(E, a, b, c)
Return relative energy resolution as function of energy
"""
function eres(E, a, b, c)
    return @. sqrt(a^2 * E + b^2  * E^2 + c^2)
end

function energy_correction(E, A, B, C)
    return @. A + E * B + E^2 * C
end

const lsnl_min_energy = 0.7
const lsnl_max_energy = 10.0

function get_forward_model(physics, assets)
    E_ana = assets.Ebins
    fine_binning_Edep = assets.fine_binning_Edep

    xsec = physics.xsec
    
    fine_binning_Edep_c = (fine_binning_Edep[1:end-1] + fine_binning_Edep[2:end]) ./ 2
    energy_response = assets.energy_response
    #=
    mesh = Newtrinos.Helpers.ibd_integral_mesh(physics.xsec, fine_binning_Edep)
    E_nu_mesh = mesh.E_nu_mesh
    integral_weights = mesh.integral_weights
    NQ = mesh.NQ
    NFc = mesh.NFc
    E_nu_GeV = E_nu_mesh ./ 1e3
    =#
    E_nu_mesh = fine_binning_Edep_c
    delta_E_nu_mesh = diff(fine_binning_Edep)
    NF = length(E_nu_mesh)
    mesh_flux = physics.flux.flux_on_mesh(E_nu_mesh)
    E_nu_GeV = E_nu_mesh ./ 1e3
    
    #final_rebin_idx = Newtrinos.Helpers.rebin_index(fine_binning_Edep, E_ana)
    # check which are actually independent and which are correlated between reactors
    ffs_symbols = [
        :double_chooz_B1_fission_fractions,
        :double_chooz_B2_fission_fractions,
    ]
    neq_symbols = [
        :double_chooz_B1_neq_scale,
        :double_chooz_B2_neq_scale,
    ]
    n_p_symbols = [
        :n_p_ND,
        :n_p_FD,
    ]

    eres_symbols = [
        :double_chooz_eres_ND,
        :double_chooz_eres_FD,
    ]

    function reactor_fluxes(params)
        flux_r(r; kw...) = mesh_flux(params.double_chooz_thermal_power_scale[r], params.reactor_energy_per_fission,
            params[ffs_symbols[r]], params.reactor_spectrum_pulls, params[neq_symbols[r]], params.double_chooz_snf_scale[r], r; kw...)
        main1, neq1, snf1, correction = flux_r(1)
        main2, neq2, snf2, _ = flux_r(2; correction)
        vcat([(main1 .* correction .+ neq1, snf1)],
             [(main2 .* correction .+ neq2, snf2),])
    end

    # for standard three-flavour vacuum oscillations the closed form of P(ν̄e → ν̄e) is used (identical to osc_prob,
    # but much cheaper with dual numbers); any other oscillation model goes through osc_prob
    osc = physics.osc
    oc = osc.cfg
    standard_osc = oc.flavour isa Newtrinos.osc.ThreeFlavour && oc.interaction isa Newtrinos.osc.Vacuum &&
                   oc.propagation isa Newtrinos.osc.Basic && oc.states isa Newtrinos.osc.All
    matter_osc =  oc.flavour isa Newtrinos.osc.ThreeFlavour && oc.interaction isa Newtrinos.osc.SI &&
                   oc.propagation isa Newtrinos.osc.Basic && oc.states isa Newtrinos.osc.All

    load_factors = assets.reactors[!, :load_factor]
    nominal_thermal_power = assets.reactors[!, :Power_GW_th]

    # E_A (correlated among all data sets), B(ND), B(FD), C(ND), C(FD)
    # e_corr_idxs = [[4, 5, 6], [1, 2, 3]]
    e_corr_idxs = [[1, 2, 4], [1, 3, 5]]    

    function get_counts(det)
        if det == :ND
            i = 1
        elseif det == :FD
            i = 2
        else
            @error "This is not allowed"
        end
        #background dictionary
        if det == :ND
            bg_dict = assets.bg_ND
            livetime_off = assets.livetime_ND_off
            livetime = assets.livetime_ND
            times = assets.ND_j
        else
            bg_dict = assets.bg_FD
            livetime_off = assets.livetime_FD_II_off
            livetime = assets.livetime_FD_II
            times = assets.FD_j
        end

        livetime_seconds = livetime * 24 * 60 * 60
        livetime_off_seconds = livetime_off * 24 * 60 * 60
        # get baselines to detector
        L = assets.reactors[!, "Baseline_$(String(det))"]
        baselines_km = L ./ 1e3
        function survival_probabilities(params)
            #matter_osc && return [osc.osc_prob(E_nu_GeV, path, layers, params, anti=true)[:, 1, 1, 1] for path in paths]
            standard_osc || return [osc.osc_prob(E_nu_GeV, [L], params, anti=true)[:, 1, 1, 1] for L in baselines_km]
            [Newtrinos.osc.nue_survival(E_nu_GeV, L, params) for L in baselines_km]
        end
        L2 = 4 * pi .* L.^2;
        invL2 = inv.(L2);

        P_th_seconds = zeros(2)

        timestamps = assets.timestamps
        dt = assets.av_dt
        
        # exposure in DAQ-dead-time-corrected seconds provided for periods
        # both reactors offline (off-off), and at least one detector is running (on)
        for reactor=1:2
            # get average load factor when running (omit shutdowns of reactor) and multiply by time for detector where at least one reactor is online
            # restrict `times` to either reactor being online
            idxs = indexin(times, timestamps[assets.B1_or_B2])
            idxs = idxs[.!(isnothing.(idxs))]
            load = load_factors[reactor][idxs] .> 0.0
            time_delta = dt[idxs]
            # weigh the load factor by the time span the reactor has the measured load factor
            av_load = sum(time_delta .* load) / sum(time_delta)
            P_th_seconds[reactor] = nominal_thermal_power[reactor] * av_load * livetime_seconds
        end

        flux_norm = 1e-45 * assets[n_p_symbols[i]] .* P_th_seconds .* invL2
        # SNF takes all livetime, regardless of reactors online or offline
        spec_prefac_snf = 1e-45 * assets[n_p_symbols[i]] * (livetime_seconds + livetime_off_seconds) .* invL2 .* nominal_thermal_power

        function neutrino_counts(params, fluxes, P)
            T = promote_type(
                eltype(params.double_chooz_thermal_power_scale),
                eltype(params.double_chooz_snf_scale),
                eltype(params.double_chooz_B1_neq_scale),
                eltype(params.double_chooz_B2_neq_scale),
                eltype(params.double_chooz_B1_fission_fractions),
                eltype(params.double_chooz_B2_fission_fractions),
                eltype(params.double_chooz_efficiency),
                eltype(params.reactor_spectrum_pulls),
                eltype(params.reactor_energy_per_fission),
                eltype(params.double_chooz_energy_correction),
                # eltype(params.double_chooz_e_scale),
                eltype(params.double_chooz_eres_ND),
                eltype(params.double_chooz_eres_FD),
                eltype(params.θ₁₃),
                eltype(params.θ₁₂),
                eltype(params.θ₂₃),
                eltype(params.Δm²₂₁),
                eltype(params.Δm²₃₁),
                eltype(params.δCP),
            )

            interm_spec = zeros(T, NF)
            @inbounds for r in 1:2
                flux_r, snf_r = fluxes[r]
                @views @. interm_spec += (params.double_chooz_thermal_power_scale[r] * flux_norm[r] * flux_r + spec_prefac_snf[r] * snf_r) * P[r]
            end
            interm_spec .*= xsec.xsec.(E_nu_mesh) .* delta_E_nu_mesh
            #multiply with energy response
            spec = energy_response * interm_spec
            E_vis_edges = energy_correction(fine_binning_Edep, params.double_chooz_energy_correction[e_corr_idxs[i]]...)
            #E_vis_edges = fine_binning_Edep * params.double_chooz_e_scale[i]
            # visible spectrum at E_fine
            evis_spectrum = Newtrinos.Helpers.project_to_bins(E_vis_edges, spec, fine_binning_Edep)
            sigma_E = eres(fine_binning_Edep_c, params[eres_symbols[i]]...)
            erec_spectrum = Newtrinos.Helpers.smear_bin_centres(evis_spectrum, sigma_E, fine_binning_Edep)
            ana_counts = Newtrinos.Helpers.project_to_bins(fine_binning_Edep, erec_spectrum, E_ana) .* params.double_chooz_efficiency[i]
            return ana_counts
        end
        function background_counts(params)
            _acc = bg_dict["acc"]
            _fast_n = bg_dict["fast_n"]
            _lihe = bg_dict["lihe"]
            return @. (_acc * params.double_chooz_acc_rate[i] + _fast_n * params.double_chooz_fast_n_rate[i] + _lihe * params.double_chooz_lihe_rate[i]) * (livetime_off + livetime)
        end
        
        neutrino_counts(params) = neutrino_counts(params, reactor_fluxes(params), survival_probabilities(params))
        neutrino_counts, background_counts
    end

    dets = [:ND, :FD]


    funcs = [get_counts(det) for det in dets]

    function forward_model(params)
        output = []
        for f in funcs
            push!(output, f[1](params) .+ f[2](params))
            #push!(output, f[1](params))
        end
        expected = vcat(output...)
        λ = max.(expected, floatmin(Float64))
        distprod(Poisson.(λ))
    end

    forward_model
end

function get_plot(physics, assets)
    function plot(params)
        fwd = get_forward_model(physics, assets)
        f = Figure()
        axes = []
        axes_rel = []

        det = []

        push!(axes, Axis(f[1, 1],  ylabel="Counts / 0.2MeV",))
        push!(axes_rel, Axis(f[2, 1], ylabel="Observed/predicted", xlabel="Prompt energy [MeV]"))

        push!(axes, Axis(f[1, 2], ylabel="Counts / 0.2MeV", ))
        push!(axes_rel, Axis(f[2, 2], ylabel="Observed/predicted", xlabel="Prompt energy [MeV]"))
        push!(det, :ND)
        push!(det, :FD)
        Ec = assets.Ec

        sig = fwd(params)
        m = mean(sig)
        s = sqrt.(var(sig))

        Ec = assets.Ec
        Ebins = assets.Ebins
        bin_width = diff(Ebins)
        hist_to_count = assets.hist_to_count
        
        for (c, (det, ax, ax_rel)) in enumerate(zip(det, axes, axes_rel))
            len = length(Ec)
            if c == 1
                _start = 1
                _end = len
            else
                _start = len + 1
                _end = 2 * len
            end
            # plot total model prediction and ratio observed/expected
            stephist!(ax, Ec, weights=m[_start:_end] ./ hist_to_count, bins=Ebins, label="Newtrinos.jl, signal")
            barplot!(ax, Ec, ((m.+s)[_start:_end]) ./ hist_to_count, width=bin_width, gap=0, fillto=((m .- s)[_start:_end]) ./ hist_to_count, alpha=0.5, label="standard deviation")
            barplot!(ax_rel, Ec, 1.0 .+ (s ./ m)[_start:_end], width=bin_width, gap=0, fillto=1.0 .- (s./m)[_start:_end], alpha=0.5, label="Standard deviation")
            hlines!(ax_rel, 1, label="Expected")
            
            #plot background contribution
            i = 0
            if det == :ND
                livetime_off = assets.livetime_ND_off
                livetime = assets.livetime_ND
                bg_dict = assets.bg_ND
                i = 1
            elseif det == :FD
                bg_dict = assets.bg_FD
                livetime_off = assets.livetime_FD_II_off
                livetime = assets.livetime_FD_II
                i = 2
            end
            
            fillto = zeros(length(Ec)) .+ 1e-10
            for bg in ["fast_n", "acc", "lihe"]
                par_key = Symbol("double_chooz_$(bg)_rate")
                counts = params[par_key][i] .* bg_dict[bg] .* (livetime + livetime_off) ./ hist_to_count
                barplot!(ax, Ec, counts .+ fillto, width=bin_width, gap=0, fillto=fillto, label=bg)
                @. fillto += counts
            end
            
            scatter!(ax, Ec, assets.observed[_start:_end] ./ hist_to_count, color=:black, label="Observed")
            scatter!(ax_rel, Ec, assets.observed[_start:_end] ./ m[_start:_end], color=:black, label="Observed")
            xlims!(ax, assets.Ebins[1], assets.Ebins[end])
            xlims!(ax_rel, assets.Ebins[1], assets.Ebins[end])
            if det == :ND
                ylims!(ax_rel, 0.98, 1.02)
                ylims!(ax, low=50)
            else
                ylims!(ax_rel, 0.95, 1.05)
                ylims!(ax, low=7)
            end
            #axislegend(ax)
        end
        rowsize!(f.layout, 1, Relative(3/4))
        rowgap!(f.layout, 1, 0)


        return f, axes, axes_rel
    end

end

end