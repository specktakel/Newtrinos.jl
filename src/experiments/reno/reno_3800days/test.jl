using Distributions
using Distributed
using DensityInterface
using BAT
using DataStructures
using Newtrinos
using FileIO
using Accessors
using CairoMakie
using CSV, DataFrames
using LinearAlgebra


addprocs(100)
@everywhere begin
    using Newtrinos
    experiments = (reno = Newtrinos.reno.configure(),)
    likelihood = Newtrinos.generate_likelihood(experiments);
end
vars_to_scan = OrderedDict()
vars_to_scan[:θ₁₃] = 10
vars_to_scan[:Δm²₃₁] = 10


#experiments = (reno=Newtrinos.reno.configure(),)
p = Newtrinos.get_params(experiments)
priors = Newtrinos.get_priors(experiments)

@reset priors.Δm²₃₁ = Uniform(0.0021, 0.0031)
#@reset priors.Δm²₂₁ = Normal(7.53e-5, 0.18e-5)
#@reset priors.θ₁₂ = Normal(deg2rad(33.41), deg2rad(0.73))
@reset priors.θ₁₃ = Uniform(asin(sqrt(0.06))/2, asin(sqrt(0.13)/2))
@reset p.θ₁₂ = asin(sqrt(0.307))
@reset priors.θ₁₂ = p.θ₁₂
@reset priors.θ₂₃ = p.θ₂₃
@reset priors.δCP = p.δCP
@reset priors.Δm²₂₁ = p.Δm²₂₁

@reset priors.reactor_spectrum_pulls = Uniform.(-1.0 .* ones(19), 1.0 .* ones(19))

if !isdir("test_output")
    mkdir("test_output")
end

for i=1:2
    # default number of iterations is insufficient for this model, yikes
    global mle = Newtrinos.find_mle(likelihood, distprod(;priors...), p)
    global p = mle[3]
end
FileIO.save("test_output/test_mle.jld2", Dict("mle"=>mle))
f = experiments.reno.plot(mle[3])
save("test_output/spectrum.png", f)

#mle = FileIO.load("test_output/test_mle.jld2")["mle"]
@time result = Newtrinos.profile(likelihood, priors, vars_to_scan, mle[3], cache_dir="test_cache", map_func=pmap)
FileIO.save("test_output/test.jld2", Dict("result" => result))
#result = FileIO.load("test_output/test.jld2")["result"]
converted = Newtrinos.NewtrinosResult(axes = (sin22theta13 = sin.(2*result.axes.θ₁₃).^2, Δm²ₑₑ = cos(p.θ₁₂)^2 .* result.axes.Δm²₃₁ .+ sin(p.θ₁₂)^2 * abs.(result.axes.Δm²₃₁ .- p.Δm²₂₁)), values=result.values);
#converted = Newtrinos.NewtrinosResult(axes = (sin22theta13 = sin.(result.axes.θ₁₃).^2, Δm²₃₁ = result.axes.Δm²₃₁), values=result.values);
fig = Figure()
ax = Axis(fig[1,1])
ax.title = "RENO NO 1,2,3 sigma C.L. contours"
scatter!(ax, sin(2 * mle[3].θ₁₃)^2, cos(mle[3].θ₁₂)^2 * mle[3].Δm²₃₁ + sin(mle[3].θ₁₂)^2 * abs.(mle[3].Δm²₃₁ .- mle[3].Δm²₂₁))
plot!(ax, converted, levels=1 .- 2*ccdf(Normal(), 1:3), label="ours", color=:blue)

df = CSV.read("data/RENO_3800d_Fig9_contours.csv", DataFrame)
for i=1:3

    mask = df[!, "sigma"] .== i
    x = df[!, "sin2_2theta13"][mask]
    y = df[!, "dm2_ee_1e-3eV2"][mask] .* 1e-3
    lines!(ax, x, y, color=:red)
end


ax.xlabel = "sin²2θ₁₃"
ax.ylabel = "Δm²31 [eV²]"
axislegend(ax)
save("test_output/contours.png", fig)

open("README.md", "w") do io
    write(io, "# RENO \n## Resources\n")
    write(io, "Data from https://doi.org/10.1103/dc6j-5ky6 (Phys. Rev. D 111, 112006), data read off by claude\n\n")
    write(io, "Additional information, such as priors, parameterisations, compiled from\n")
    write(io, "https://doi.org/10.1103/PhysRevD.98.012002, https://doi.org/10.1103/PhysRevLett.116.211801, https://doi.org/10.1103/PhysRevD.104.L111301")

    write(io, "\n## Test output plots\n")
    write(io, "These plots are generated using 19 parameters on the reactor spectrum, constrained by the near detector for direct comparison with the RENO publications.")
    write(io, "![Comparison](test_output/spectrum.png)\n")
    write(io, "![Contours](test_output/contours.png)")
    write(io, "## Meta Information\n")
    for (key, value) in result.meta
        write(io, "- **$(key)**: $(value)\n")
    end
end