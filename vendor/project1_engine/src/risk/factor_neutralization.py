from __future__ import annotations















import numpy as np







import pandas as pd















from src.portfolio.construction import (







    build_equal_weight_long_short_portfolio,







    signal_weighted_long_short_weights,







    calculate_portfolio_returns,







    calculate_turnover,







)







from src.risk.factor_construction import construct_factor_returns







from src.risk.factor_analysis import calculate_factor_regression







from src.risk.factor_inference import summarize_factor_hac_inference























PERIODS_PER_YEAR = 252























def _extract_portfolio_return_series(portfolio_returns) -> pd.Series:







    """Normalize portfolio-return output to a Date-indexed Series."""







    if isinstance(portfolio_returns, pd.Series):







        result = portfolio_returns.copy()







        if result.index.name != "Date":







            result.index = pd.to_datetime(result.index)







        return result.sort_index().rename("portfolio_return")















    if not isinstance(portfolio_returns, pd.DataFrame):







        raise TypeError("portfolio_returns must be a pandas Series or DataFrame.")















    if "Date" in portfolio_returns.columns and "portfolio_return" in portfolio_returns.columns:







        result = portfolio_returns.copy()







        result["Date"] = pd.to_datetime(result["Date"])







        return (







            result.set_index("Date")["portfolio_return"]







            .sort_index()







            .rename("portfolio_return")







        )















    if portfolio_returns.index.name == "Date" and "portfolio_return" in portfolio_returns.columns:







        return portfolio_returns["portfolio_return"].sort_index().rename("portfolio_return")















    raise ValueError(







        "Could not identify Date and portfolio_return in portfolio_returns."







    )























def _build_equal_weighted_portfolio(







    data: pd.DataFrame,







    signal_column: str = "reversal_5d",







    return_column: str = "forward_return_1d",







    date_column: str = "Date",







    group_column: str = "Symbol",







    n_quantiles: int = 10,







    gross_exposure: float = 1.0,







):







    """Build the equal-weighted Q10-minus-Q1 portfolio used in NB04."""







    weights, portfolio_returns, _exposure = build_equal_weight_long_short_portfolio(







        df=data,







        signal_column=signal_column,







        return_column=return_column,







        n_quantiles=n_quantiles,







        gross_exposure=gross_exposure,







        date_column=date_column,







        group_column=group_column,







    )















    returns = _extract_portfolio_return_series(portfolio_returns)















    turnover = calculate_turnover(







        weights,







        weight_column="weight",







        date_column=date_column,







        group_column=group_column,







    )















    turnover = (







        turnover.set_index(date_column)["turnover"]







        .reindex(returns.index)







        .fillna(0.0)







        .sort_index()







    )















    return weights, returns, turnover























def _build_signal_weighted_portfolio(







    data: pd.DataFrame,







    signal_column: str = "reversal_5d",







    return_column: str = "forward_return_1d",







    date_column: str = "Date",







    group_column: str = "Symbol",







    n_quantiles: int = 10,







    gross_exposure: float = 1.0,







):







    """







    Build the canonical NB04/OOS signal-weighted Q10/Q1 portfolio.















    Q10 is long, Q1 is short, and absolute signal magnitude controls







    the relative weight within each side.







    """







    required = [date_column, group_column, signal_column, return_column]







    missing = [c for c in required if c not in data.columns]







    if missing:







        raise ValueError(f"Missing required columns: {missing}")















    rows = []







    for date, cross_section in data.groupby(date_column, sort=True):







        cs = cross_section.dropna(subset=[signal_column, return_column]).copy()







        if len(cs) < n_quantiles:







            continue















        ranks = cs[signal_column].rank(method="first", ascending=True)







        quantiles = (







            pd.qcut(







                ranks,







                q=n_quantiles,







                labels=False,







                duplicates="drop",







            ).astype(int)







            + 1







        )







        cs["_signal_quantile"] = quantiles















        weights = signal_weighted_long_short_weights(







            cs,







            signal_column=signal_column,







            quantile_column="_signal_quantile",







            n_quantiles=n_quantiles,







            gross_exposure=gross_exposure,







            date_column=date_column,







        )















        cs["_weight"] = weights["weight"].to_numpy(dtype=float)







        cs[date_column] = pd.to_datetime(date)







        rows.append(cs[[date_column, group_column, "_weight", return_column]])















    if not rows:







        raise ValueError("No valid daily observations for signal-weighted portfolio.")















    weighted = pd.concat(rows, ignore_index=True)







    weighted = weighted.rename(columns={"_weight": "weight"})















    portfolio_returns = calculate_portfolio_returns(







        weighted,







        weight_column="weight",







        return_column=return_column,







        date_column=date_column,







    )















    returns = _extract_portfolio_return_series(portfolio_returns)















    turnover = calculate_turnover(







        weighted,







        weight_column="weight",







        date_column=date_column,







        group_column=group_column,







    )







    turnover = (







        turnover.set_index(date_column)["turnover"]







        .reindex(returns.index)







        .fillna(0.0)







        .sort_index()







    )















    return weighted, returns, turnover























def build_reversal_portfolios(







    panel: pd.DataFrame,







    signal_column: str = "reversal_5d",







    return_column: str = "forward_return_1d",







    n_quantiles: int = 10,







    gross_exposure: float = 1.0,







    portfolio_types: tuple[str, ...] = (







        "equal_weighted",







        "signal_weighted",







    ),







) -> dict:







    """







    Build the two NB04 reversal portfolio specifications.















    equal_weighted:







        Q10 long / Q1 short, equal weights within each side.















    signal_weighted:







        Q10 long / Q1 short, absolute signal magnitude determines







        relative weights within each side.







    """







    data = panel.copy()







    data["Date"] = pd.to_datetime(data["Date"])







    data = data.dropna(subset=[signal_column, return_column]).copy()















    results = {}















    for portfolio_type in portfolio_types:







        if portfolio_type == "equal_weighted":







            weights, returns, turnover = _build_equal_weighted_portfolio(







                data=data,







                signal_column=signal_column,







                return_column=return_column,







                n_quantiles=n_quantiles,







                gross_exposure=gross_exposure,







            )







        elif portfolio_type == "signal_weighted":







            weights, returns, turnover = _build_signal_weighted_portfolio(







                data=data,







                signal_column=signal_column,







                return_column=return_column,







                n_quantiles=n_quantiles,







                gross_exposure=gross_exposure,







            )







        else:







            raise ValueError(







                f"Unsupported portfolio_type={portfolio_type!r}. "







                "Use 'equal_weighted' or 'signal_weighted'."







            )















        results[portfolio_type] = {







            "weights": weights,







            "returns": returns,







            "turnover": turnover,







        }















    return results























def construct_available_factor_returns(







    panel: pd.DataFrame,







    include_momentum: bool = True,







    include_size: bool | None = None,







    include_value: bool | None = None,







) -> pd.DataFrame:







    """







    Construct the factors supported by the existing factor_construction.py.















    Market and momentum are available from the existing research panel.







    Size requires market_cap; value requires book_to_market.















    If include_size/include_value is None, they are included only when







    their required panel columns are actually present. No factor data are







    fabricated.







    """







    data = panel.copy()







    data["Date"] = pd.to_datetime(data["Date"])















    if include_size is None:







        include_size = "market_cap" in data.columns















    if include_value is None:







        include_value = "book_to_market" in data.columns















    if include_size and "market_cap" not in data.columns:







        raise ValueError(







            "include_size=True requires the point-in-time 'market_cap' column."







        )















    if include_value and "book_to_market" not in data.columns:







        raise ValueError(







            "include_value=True requires the point-in-time 'book_to_market' column."







        )















    required = ["Date", "Symbol", "forward_return_1d"]







    missing = [c for c in required if c not in data.columns]







    if missing:







        raise ValueError(f"Missing required columns: {missing}")















    return construct_factor_returns(







        data,







        include_momentum=include_momentum,







        include_size=include_size,







        include_value=include_value,







    )























def run_factor_neutralization(







    panel: pd.DataFrame,







    signal_column: str = "reversal_5d",







    return_column: str = "forward_return_1d",







    portfolio_types: tuple[str, ...] = (







        "equal_weighted",







        "signal_weighted",







    ),







    include_momentum: bool = True,







    include_size: bool | None = None,







    include_value: bool | None = None,







    hac_max_lag: int = 5,







    confidence_level: float = 0.95,







    n_quantiles: int = 10,







    gross_exposure: float = 1.0,







) -> dict:







    """







    Run factor-neutralization tests on the reversal portfolios.















    Model:







        R_p,t - R_f =







            alpha







            + beta_M MKT_t







            + beta_MOM MOM_t







            + beta_S SIZE_t







            + beta_V VALUE_t







            + epsilon_t















    Only factors actually available from factor_construction.py are included.















    The primary falsification quantity is the HAC-inferred regression alpha.







    """







    portfolios = build_reversal_portfolios(







        panel=panel,







        signal_column=signal_column,







        return_column=return_column,







        n_quantiles=n_quantiles,







        gross_exposure=gross_exposure,







        portfolio_types=portfolio_types,







    )















    factors = construct_available_factor_returns(







        panel=panel,







        include_momentum=include_momentum,







        include_size=include_size,







        include_value=include_value,







    )















    regression_results = {}







    hac_tables = []







    alpha_rows = []















    for portfolio_name, portfolio in portfolios.items():







        returns = portfolio["returns"].rename("portfolio_return")















        aligned = pd.concat(







            [returns, factors],







            axis=1,







            join="inner",







        ).dropna()















        if len(aligned) < 2:







            raise ValueError(







                f"Insufficient aligned observations for {portfolio_name}."







            )















        regression = calculate_factor_regression(







            portfolio_returns=aligned["portfolio_return"],







            factor_returns=aligned[factors.columns],







            risk_free_rate=0.0,







        )















        hac = summarize_factor_hac_inference(







            portfolio_returns=aligned["portfolio_return"],







            factor_returns=aligned[factors.columns],







            risk_free_rate=0.0,







            bandwidth=hac_max_lag,







            confidence_level=confidence_level,







        )















        alpha_row = hac.loc[hac["factor"].eq("alpha")].iloc[0]















        regression_results[portfolio_name] = {







            "regression": regression,







            "hac_inference": hac,







            "aligned_data": aligned,







            "returns": portfolio["returns"],







            "turnover": portfolio["turnover"],







        }















        hac_table = hac.copy()







        hac_table.insert(0, "portfolio", portfolio_name)







        hac_tables.append(hac_table)















        alpha_rows.append(







            {







                "portfolio": portfolio_name,







                "observations": int(regression["observations"]),







                "daily_alpha": float(regression["alpha"]),







                "annualized_alpha": float(







                    regression["alpha"] * PERIODS_PER_YEAR







                ),







                "alpha_hac_se": float(alpha_row["hac_standard_error"]),







                "alpha_t_stat": float(alpha_row["t_statistic"]),







                "alpha_p_value": float(alpha_row["p_value_two_sided"]),







                "alpha_ci_lower": float(







                    alpha_row["confidence_interval_lower"]







                ),







                "alpha_ci_upper": float(







                    alpha_row["confidence_interval_upper"]







                ),







                "r_squared": float(regression["r_squared"]),







                "mean_daily_turnover": float(







                    portfolio["turnover"].mean()







                ),







            }







        )















    return {







        "factor_returns": factors,







        "portfolio_results": regression_results,







        "factor_hac_summary": pd.concat(







            hac_tables,







            ignore_index=True,







        ),







        "alpha_summary": pd.DataFrame(alpha_rows),







        "metadata": {







            "signal": signal_column,







            "forward_return": return_column,







            "portfolio_types": list(portfolio_types),







            "include_momentum": include_momentum,







            "include_size": "size_factor" in factors.columns,







            "include_value": "value_factor" in factors.columns,







            "factor_columns": list(factors.columns),







            "hac_max_lag": hac_max_lag,







            "confidence_level": confidence_level,







            "n_quantiles": n_quantiles,







            "gross_exposure": gross_exposure,







        },







    }





def save_factor_neutralization_results(

    result: dict,

    output_dir,

) -> None:

    """Save compact factor-neutralization outputs as parquet files."""

    from pathlib import Path



    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)



    factor_returns = result["factor_returns"]



    if not isinstance(factor_returns, pd.DataFrame):

        raise TypeError(

            "result['factor_returns'] must be a pandas DataFrame."

        )



    factor_returns.to_parquet(

        output_dir / "factor_returns.parquet"

    )



    result["alpha_summary"].to_parquet(

        output_dir / "factor_neutralized_alpha_summary.parquet",

        index=False,

    )



    result["factor_hac_summary"].to_parquet(

        output_dir / "factor_neutralized_hac_summary.parquet",

        index=False,

    )



    for portfolio_name, portfolio_result in result["portfolio_results"].items():

        portfolio_result["aligned_data"].to_parquet(

            output_dir / f"{portfolio_name}_factor_aligned_data.parquet"

        )
