using Gridap
using GridapGeosciences
using BenchmarkTools
using DrWatson
using DataFrames


RADIUS = 1.0
dir = datadir("assembly")

df = collect_results(dir)
sort!(df, [:p_fe, :NUM_REF])

nrefs  = sort(unique(df.NUM_REF))
ncells = 6*(4 .^ nrefs)

# least-squares fit y = a + b*N
function linfit(N, y)
  A = hcat(ones(length(N)), N)
  a, b = A \ y
  a, b
end

# for p in sort(unique(df.p_fe))
p = 1
  sub = df[df.p_fe .== p, :]
  N   = ncells

  mem_int   = Float64.(memory.(sub.b_int)); mem_ext   = Float64.(memory.(sub.b_ext))
  alloc_int = Float64.(allocs.(sub.b_int)); alloc_ext = Float64.(allocs.(sub.b_ext))
  t_int     = time.(minimum.(sub.b_int));    t_ext     = time.(minimum.(sub.b_ext))

  # fits: memory = a + b*N  (a = fixed bytes, b = bytes/cell)
  ai, bi = linfit(N, mem_int);   ae, be = linfit(N, mem_ext)
  ci, di = linfit(N, t_int); ce, de = linfit(N, t_ext)


# end

# M_int = ai .+ bi .* N
# M_ext = ae .+ be .* N

# using Plots
# plot()
# plot!(N,M_int,lw=3,marker=:circle)
# plot!(N,mem_int,lw=3,marker=:square)
# plot!(yaxis=:log10,xaxis=:log10)
