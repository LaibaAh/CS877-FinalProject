"""Exact sample-average fixed-routing LPs for common-path FIGRET comparisons.

The output is one fixed split vector, independent of the next demand. Optima
are optional positive scenario loss denominators, never deployment inputs.
Solver failure/infeasibility is returned explicitly; a budget is never relaxed.
"""
from __future__ import annotations

from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def empirical_cvar(values, beta=0.9):
    """Upper-tail CVaR of a uniform empirical distribution (fractional boundary)."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError('values must be a nonempty finite vector')
    if not np.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError('beta must satisfy 0 <= beta < 1')
    ordered = np.sort(a)[::-1]
    size = (1.0-float(beta))*a.size
    whole = int(np.floor(size))
    fraction = size-whole
    total = ordered[:whole].sum()
    if fraction > 0 and whole < a.size:
        total += fraction*ordered[whole]
    return float(total/size)


def _inputs(demands, incidence, path_commodity, capacities, optima):
    demand = np.asarray(demands, dtype=float)
    capacity = np.asarray(capacities, dtype=float)
    matrix = sparse.csr_matrix(incidence, dtype=float)
    commodity_raw = np.asarray(path_commodity)
    if demand.ndim != 2 or not all(demand.shape):
        raise ValueError('demands must have nonempty shape [scenarios, commodities]')
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError('demands must be finite and nonnegative')
    if capacity.ndim != 1 or not capacity.size or not np.isfinite(capacity).all() or (capacity <= 0).any():
        raise ValueError('capacities must be a positive finite vector')
    if matrix.ndim != 2 or not matrix.shape[0] or matrix.shape[1] != capacity.size:
        raise ValueError('incidence must have shape [paths, edges]')
    matrix.sum_duplicates()
    if not np.isfinite(matrix.data).all() or not np.isin(matrix.data, [0, 1]).all():
        raise ValueError('incidence entries must be binary and finite')
    if (np.asarray(matrix.sum(axis=1)).ravel() < 1).any():
        raise ValueError('every path must use at least one edge')
    if commodity_raw.ndim != 1 or commodity_raw.size != matrix.shape[0]:
        raise ValueError('path_commodity must have one integer per path')
    if not np.issubdtype(commodity_raw.dtype, np.number) or not np.isfinite(commodity_raw).all():
        raise ValueError('path_commodity must contain finite integers')
    if (commodity_raw != np.floor(commodity_raw)).any() or (commodity_raw < 0).any() or (commodity_raw >= demand.shape[1]).any():
        raise ValueError('path_commodity must identify existing commodities')
    commodity = commodity_raw.astype(np.int64)
    if np.unique(commodity).size != demand.shape[1]:
        raise ValueError('every commodity must have a candidate path')
    denominator = np.ones(demand.shape[0]) if optima is None else np.asarray(optima, dtype=float)
    if denominator.shape != (demand.shape[0],) or not np.isfinite(denominator).all() or (denominator <= 0).any():
        raise ValueError('optima must have one positive finite value per scenario')
    return demand, matrix, commodity, capacity, denominator


def routing_losses(splits, demands, incidence, path_commodity, capacities, optima=None):
    """Evaluate a fixed per-commodity simplex vector; no solver/selection occurs."""
    demand, matrix, commodity, capacity, denominator = _inputs(
        demands, incidence, path_commodity, capacities, optima)
    x = np.asarray(splits, dtype=float)
    if x.shape != (matrix.shape[0],) or not np.isfinite(x).all() or (x < -1e-8).any():
        raise ValueError('splits must be a finite nonnegative path vector')
    totals = np.bincount(commodity, weights=x, minlength=demand.shape[1])
    if not np.allclose(totals, 1, rtol=0, atol=1e-7):
        raise ValueError('splits must sum to one within every commodity')
    path_flow = demand[:, commodity]*x[None, :]
    edge_flow = np.asarray(matrix.T.dot(path_flow.T).T)
    return np.max(edge_flow/capacity[None, :], axis=1)/denominator


def solve_fixed(demands, incidence, path_commodity, capacities, optima=None,
                objective='mean', beta=0.9, mean_budget=None, time_limit=120,
                tail_mode='normalized'):
    """Solve a global fixed-split empirical mean or CVaR routing problem.

    `mean_budget` bounds empirical mean loss in the supplied scenarios. It is
    neither a per-scenario bound nor a guarantee on unseen demand. Returned
    metrics are evaluated from the actual split vector, not slack LP variables.
    A failed solve returns splits/metrics as None, never an unverified fallback.
    """
    start = perf_counter()
    demand, matrix, commodity, capacity, denominator = _inputs(
        demands, incidence, path_commodity, capacities, optima)
    if objective not in {'mean', 'cvar'}:
        raise ValueError("objective must be 'mean' or 'cvar'")
    if tail_mode not in {'normalized','absolute'}:
        raise ValueError("tail_mode must be 'normalized' or 'absolute'")
    if not np.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError('beta must satisfy 0 <= beta < 1')
    if mean_budget is not None and (not np.isfinite(mean_budget) or mean_budget < 0):
        raise ValueError('mean_budget must be finite and nonnegative')
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be finite and positive')
    scenarios, commodities = demand.shape
    paths, edges = matrix.shape
    tail = objective == 'cvar'
    variables = paths+scenarios+(1+scenarios if tail else 0)
    # Rows (t,e): sum_p demand[t,c(p)]*inc[p,e]/(cap[e]*opt[t])*x[p] - u[t] <= 0.
    incidence_coo = matrix.tocoo()
    scenario_id = np.repeat(np.arange(scenarios), incidence_coo.nnz)
    edge_id = np.tile(incidence_coo.col, scenarios)
    path_id = np.tile(incidence_coo.row, scenarios)
    values = demand[scenario_id, commodity[path_id]]*np.tile(incidence_coo.data, scenarios)
    values /= capacity[edge_id]*denominator[scenario_id]
    routing_rows = scenario_id*edges+edge_id
    coefficient = sparse.coo_matrix((values, (routing_rows,path_id)),
                                    shape=(scenarios*edges, variables)).tocsr()
    u_rows = np.arange(scenarios*edges)
    u_columns = paths+np.repeat(np.arange(scenarios), edges)
    coefficient += sparse.coo_matrix((-np.ones(scenarios*edges), (u_rows,u_columns)),
                                     shape=coefficient.shape).tocsr()
    constraints = [coefficient]
    upper = [np.zeros(scenarios*edges)]
    cost = np.zeros(variables)
    if tail:
        tau = paths+scenarios
        z = tau+1+np.arange(scenarios)
        row = np.tile(np.arange(scenarios),3)
        col = np.concatenate([paths+np.arange(scenarios), np.full(scenarios,tau), z])
        val = np.concatenate([denominator if tail_mode=='absolute' else np.ones(scenarios), -np.ones(2*scenarios)])
        constraints.append(sparse.coo_matrix((val,(row,col)),shape=(scenarios,variables)).tocsr())
        upper.append(np.zeros(scenarios))
        cost[tau] = 1
        cost[z] = 1/((1-beta)*scenarios)
    else:
        cost[paths:paths+scenarios] = 1/scenarios
    if mean_budget is not None:
        constraints.append(sparse.coo_matrix((np.full(scenarios,1/scenarios),
            (np.zeros(scenarios,dtype=int),paths+np.arange(scenarios))),shape=(1,variables)).tocsr())
        upper.append(np.array([mean_budget]))
    simplex = sparse.coo_matrix((np.ones(paths),(commodity,np.arange(paths))),
                                shape=(commodities,variables)).tocsr()
    all_constraints = sparse.vstack(constraints,format='csr')
    upper_vector = np.concatenate(upper)
    result = linprog(cost, A_ub=all_constraints, b_ub=upper_vector,
                     A_eq=simplex,b_eq=np.ones(commodities),bounds=(0,None),
                     method='highs',options={'time_limit':float(time_limit)})
    names = {0:'optimal',1:'limit_reached',2:'infeasible',3:'unbounded',4:'numerical_failure'}
    record = dict(splits=None,status=names.get(result.status,'solver_failure'),
        success=False,message=result.message,objective=None,mean=None,cvar=None,
        max_constraint_violation=None,runtime_seconds=perf_counter()-start,
        solver_status=int(result.status),objective_kind=objective,beta=float(beta),
        mean_budget=mean_budget,scenario_count=scenarios,tail_mode=tail_mode,
        normalized_cvar=None,absolute_cvar=None)
    if not result.success:
        return record
    x = result.x[:paths]
    # Do not project or repair a solver output, as that could invalidate a budget.
    losses = routing_losses(x,demand,matrix,commodity,capacity,denominator)
    violations = [float(np.max(np.abs(simplex.dot(result.x)-1))),float(max(0,-x.min()))]
    violations.append(float(max(0,np.max(all_constraints.dot(result.x)-upper_vector))))
    if mean_budget is not None:
        violations.append(float(max(0,losses.mean()-mean_budget)))
    normalized_cvar = empirical_cvar(losses,beta)
    absolute_cvar = empirical_cvar(losses*denominator,beta)
    selected_cvar = absolute_cvar if tail_mode=='absolute' else normalized_cvar
    actual_objective = float(losses.mean()) if objective == 'mean' else selected_cvar
    violations.append(float(abs(actual_objective-result.fun)))
    violation = max(violations)
    valid = violation <= 1e-6*max(1,abs(actual_objective))
    record.update(splits=x,success=valid,status='optimal' if valid else 'invalid_solution',
        objective=actual_objective,mean=float(losses.mean()),cvar=selected_cvar,
        normalized_cvar=normalized_cvar,absolute_cvar=absolute_cvar,
        max_constraint_violation=violation,runtime_seconds=perf_counter()-start,
        solver_objective=float(result.fun))
    return record


def calibrate_mixture(base_edge_loads, risk_edge_loads, optima=None, beta=0.9,
                      relative_mean_budget=0.0,tail_mode='normalized'):
    """Calibrate one deployment-constant mixing coefficient on supplied scenarios.

    Inputs are absolute edge utilizations, before taking their maximum. The
    returned policy mixes routing shares, equivalently these edge utilizations,
    and only then computes MLU. A second LP minimizes alpha among solutions
    within 1e-9 of the primary CVaR optimum. The mean bound is never relaxed;
    the solver's declared primal/dual feasibility tolerance is 1e-9.
    """
    start = perf_counter()
    base = np.asarray(base_edge_loads,dtype=float)
    risk = np.asarray(risk_edge_loads,dtype=float)
    if base.ndim != 2 or not all(base.shape) or risk.shape != base.shape:
        raise ValueError('base and risk edge loads must have identical nonempty [scenarios, edges] shape')
    if not np.isfinite(base).all() or not np.isfinite(risk).all() or (base < 0).any() or (risk < 0).any():
        raise ValueError('edge utilizations must be finite and nonnegative')
    if not np.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError('beta must satisfy 0 <= beta < 1')
    if tail_mode not in {'normalized','absolute'}:
        raise ValueError("tail_mode must be 'normalized' or 'absolute'")
    if not np.isfinite(relative_mean_budget) or relative_mean_budget < 0:
        raise ValueError('relative_mean_budget must be finite and nonnegative')
    scenarios, edges = base.shape
    denominator = np.ones(scenarios) if optima is None else np.asarray(optima,dtype=float)
    if denominator.shape != (scenarios,) or not np.isfinite(denominator).all() or (denominator <= 0).any():
        raise ValueError('optima must have one positive finite value per scenario')
    b = base/denominator[:,None]
    change = (risk-base)/denominator[:,None]
    teacher_mean = float(np.max(b,axis=1).mean())
    mean_bound = teacher_mean*(1+relative_mean_budget)
    # alpha, u[scenarios], tau, z[scenarios]
    variables = 2*scenarios+2
    tau = scenarios+1
    z = tau+1+np.arange(scenarios)
    row = np.concatenate([np.arange(scenarios*edges), np.arange(scenarios*edges)])
    column = np.concatenate([np.zeros(scenarios*edges,dtype=int),1+np.repeat(np.arange(scenarios),edges)])
    values = np.concatenate([change.ravel(),-np.ones(scenarios*edges)])
    loads = sparse.coo_matrix((values,(row,column)),shape=(scenarios*edges,variables)).tocsr()
    row = np.tile(np.arange(scenarios),3)
    column = np.concatenate([1+np.arange(scenarios),np.full(scenarios,tau),z])
    values = np.concatenate([denominator if tail_mode=='absolute' else np.ones(scenarios),-np.ones(2*scenarios)])
    tail = sparse.coo_matrix((values,(row,column)),shape=(scenarios,variables)).tocsr()
    budget = sparse.coo_matrix((np.full(scenarios,1/scenarios),
        (np.zeros(scenarios,dtype=int),1+np.arange(scenarios))),shape=(1,variables)).tocsr()
    constraints = sparse.vstack([loads,tail,budget],format='csr')
    upper = np.concatenate([-b.ravel(),np.zeros(scenarios),[mean_bound]])
    cost = np.zeros(variables)
    cost[tau] = 1
    cost[z] = 1/((1-beta)*scenarios)
    bounds = [(0,1)]+[(0,None)]*(variables-1)
    options = dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    primary = linprog(cost,A_ub=constraints,b_ub=upper,bounds=bounds,method='highs',options=options)
    record = dict(alpha=None,success=False,status='solver_failure',mean=None,cvar=None,
        teacher_mean=teacher_mean,mean_budget=mean_bound,beta=float(beta),tail_mode=tail_mode,
        normalized_cvar=None,absolute_cvar=None,
        relative_mean_budget=float(relative_mean_budget),solver_status=int(primary.status),
        message=primary.message,feasibility_tolerance=1e-9,tie_objective_slack=1e-9,
        runtime_seconds=perf_counter()-start,max_constraint_violation=None)
    if not primary.success:
        return record
    secondary_cost = np.zeros(variables)
    secondary_cost[0] = 1
    secondary_constraints = sparse.vstack([constraints,sparse.csr_matrix(cost[None,:])],format='csr')
    secondary_upper = np.concatenate([upper,[primary.fun+1e-9]])
    secondary = linprog(secondary_cost,A_ub=secondary_constraints,b_ub=secondary_upper,
        bounds=bounds,method='highs',options=options)
    record.update(solver_objective=float(primary.fun),secondary_solver_status=int(secondary.status))
    if not secondary.success:
        record.update(status='secondary_solver_failure',message=secondary.message,runtime_seconds=perf_counter()-start)
        return record
    alpha = float(secondary.x[0])
    losses = np.max(b+alpha*change,axis=1)
    mean = float(losses.mean())
    normalized_cvar = empirical_cvar(losses,beta)
    absolute_cvar = empirical_cvar(losses*denominator,beta)
    cvar = absolute_cvar if tail_mode=='absolute' else normalized_cvar
    violation = max(0.,-alpha,alpha-1,mean-mean_bound,
        cvar-primary.fun-1e-9,float(np.max(secondary_constraints.dot(secondary.x)-secondary_upper)))
    valid = violation <= 5e-9*max(1.,abs(mean_bound),abs(primary.fun))
    record.update(alpha=alpha,success=valid,status='optimal' if valid else 'invalid_solution',
        mean=mean,cvar=cvar,normalized_cvar=normalized_cvar,absolute_cvar=absolute_cvar,
        max_constraint_violation=float(violation),
        runtime_seconds=perf_counter()-start,message=secondary.message,
        tie_rule='smallest alpha within 1e-9 of optimal CVaR')
    return record
