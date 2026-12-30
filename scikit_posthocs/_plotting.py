from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
from matplotlib import colors, pyplot
from matplotlib.axes import Axes
from matplotlib.cbook import normalize_kwargs
from matplotlib.colorbar import Colorbar, ColorbarBase
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.text import Text
from pandas import DataFrame, Index, Series
from seaborn import heatmap


def sign_array(p_values: Union[List, np.ndarray, DataFrame], alpha: float = 0.05) -> np.ndarray:
    """Significance array.

    Converts an array with p values to a significance array where
    0 is False (not significant), 1 is True (significant),
    and -1 is for diagonal elements.

    Parameters
    ----------
    p_values : Union[List, np.ndarray, DataFrame]
        Any object exposing the array interface and containing
        p values.

    alpha : float = 0.05
        Significance level. Default is 0.05.

    Returns
    -------
    result : numpy.ndarray
        Array where 0 is False (not significant), 1 is True (significant),
        and -1 is for diagonal elements.

    Examples
    --------
    >>> import numpy as np
    >>> import scikit_posthocs as ph
    >>> p_values = np.array([[ 1.        ,  0.00119517,  0.00278329],
    ...                      [ 0.00119517,  1.        ,  0.18672227],
    ...                      [ 0.00278329,  0.18672227,  1.        ]])
    >>> ph.sign_array(p_values)
    array([[-1.,  1.,  1.],
           [ 1., -1.,  0.],
           [ 1.,  0., -1.]])
    """
    p_array = np.asarray(p_values, dtype=float)
    sig_array = np.where(np.isnan(p_array), np.nan, p_array < alpha)
    np.fill_diagonal(sig_array, -1)

    return sig_array


def _is_sign_array(values: np.ndarray) -> bool:
    """Tell float output of sign_array apart from p values."""
    if not np.issubdtype(values.dtype, np.floating):
        return False
    # sign_array sets the diagonal to -1 and keeps missing p values as NaN.
    known = np.isnan(values) | np.isin(values, (-1, 0, 1))
    return bool(known.all() and (np.diagonal(values) == -1).all())


def sign_table(
    p_values: Union[List, np.ndarray, DataFrame], lower: bool = True, upper: bool = True
) -> DataFrame:
    """Significance table.

    Returns table that can be used in a publication. P values are replaced
    with asterisks: \\* - p < 0.05, \\*\\* - p < 0.01, \\*\\*\\* - p < 0.001.
    Pairs that a test against a control does not compare are left blank.

    Parameters
    ----------
    p_values : Union[List, np.ndarray, DataFrame]
        Any object exposing the array interface and containing
        p values.

    lower : bool
        Defines whether to return the lower triangle.

    upper : bool
        Defines whether to return the upper triangle.

    Returns
    -------
    result : pandas.DataFrame
        P values masked with asterisks.

    Examples
    --------
    >>> import numpy as np
    >>> import scikit_posthocs as ph
    >>> p_values = np.array([[-1.        ,  0.00119517,  0.00278329],
    ...                      [ 0.00119517, -1.        ,  0.18672227],
    ...                      [ 0.00278329,  0.18672227, -1.        ]])
    >>> ph.sign_table(p_values).loc[0, 1]
    '**'
    """
    if not any([lower, upper]):
        raise ValueError("Either lower or upper triangle must be returned")

    pv = DataFrame(p_values, copy=True) if not isinstance(p_values, DataFrame) else p_values.copy()

    levels = [
        pv >= 0.05,
        (pv < 0.001) & (pv >= 0),
        (pv < 0.01) & (pv >= 0.001),
        (pv < 0.05) & (pv >= 0.01),
    ]
    ns, three, two, one = (level.fillna(False).astype(bool) for level in levels)
    not_compared = pv.isna() & ("control" in pv.attrs)

    pv = pv.astype(str)
    pv[ns] = "NS"
    pv[three] = "***"
    pv[two] = "**"
    pv[one] = "*"
    pv[not_compared] = ""

    for i in range(pv.shape[0]):
        pv.iat[i, i] = "-"
    if not lower:
        pv = pv.where(~np.tril(np.ones(pv.shape, dtype=bool), -1), other="")
    elif not upper:
        pv = pv.where(~np.triu(np.ones(pv.shape, dtype=bool), 1), other="")

    return pv


def sign_plot(
    x: Union[List, np.ndarray, DataFrame],
    g: Union[List, np.ndarray, None] = None,
    flat: bool = False,
    labels: bool = True,
    cmap: Optional[List] = None,
    cbar_ax_bbox: Optional[Tuple[float, float, float, float]] = None,
    ax: Optional[Axes] = None,
    **kwargs,
) -> Union[Axes, Tuple[Axes, Colorbar]]:
    """Significance plot, a heatmap of p values (based on Seaborn).

    Parameters
    ----------
    x : Union[List, np.ndarray, DataFrame]
        If `flat` is False (default), `x` must be a square array, any object
        exposing the array interface, containing p values. If `flat` is True,
        `x` must be a sign_array
        (returned by :py:meth:`scikit_posthocs.sign_array` function).

    g : Union[List, np.ndarray]
        An array, any object exposing the array interface, containing
        group names.

    flat : bool
        If `flat` is True, plots a significance array as a heatmap using
        seaborn. If `flat` is False (default), plots an array of p values.
        Non-flat mode is useful if you need to  differentiate significance
        levels visually. It is the preferred mode.

    labels : bool
        Plot axes labels (default) or not.

    cmap : list
        1) If flat is False (default):
        List consisting of five elements, that will be exported to
        ListedColormap method of matplotlib. First is for diagonal
        elements, second is for non-significant elements, third is for
        p < 0.001, fourth is for p < 0.01, fifth is for p < 0.05.

        2) If flat is True:
        List consisting of three elements, that will be exported to
        ListedColormap method of matplotlib. First is for diagonal
        elements, second is for non-significant elements, third is for
        significant ones.
        3) If not defined, default colormaps will be used.

    cbar_ax_bbox : list
        Colorbar axes position rect [left, bottom, width, height] where
        all quantities are in fractions of figure width and height.
        Refer to `matplotlib.figure.Figure.add_axes` for more information.
        Default is [0.95, 0.35, 0.04, 0.3].

    ax : SubplotBase
        Axes in which to draw the plot, otherwise use the currently-active
        Axes.

    kwargs
        Keyword arguments to be passed to seaborn heatmap method. These
        keyword args cannot be used: cbar, vmin, vmax, center.

    Returns
    -------
    ax : matplotlib.axes._subplots.AxesSubplot
        Axes object with the heatmap.

    cbar : matplotlib.colorbar.Colorbar
        ColorBar object if `flat` is set to False.

    Examples
    --------
    >>> import numpy as np
    >>> import scikit_posthocs as ph
    >>> x = np.array([[ 1, 1, 1],
    ...               [ 1, 1, 0],
    ...               [ 1, 0, 1]])
    >>> ph.sign_plot(x, flat = True)
    """
    for key in ["cbar", "vmin", "vmax", "center"]:
        if key in kwargs:
            del kwargs[key]

    if isinstance(x, DataFrame):
        df = x.copy()
    else:
        if g is None or len(g) == 0:
            g = np.arange(len(x))
        df = DataFrame(x, index=Index(g), columns=Index(g), copy=True)

    dtype = df.values.dtype

    if flat and not np.issubdtype(dtype, np.integer) and not _is_sign_array(df.values):
        raise ValueError("X should be a sign_array or DataFrame of integers")
    elif not np.issubdtype(dtype, np.floating) and not flat:
        raise ValueError("X should be an array or DataFrame of float p values")

    if not cmap and flat:
        # format: diagonal, non-significant, significant
        cmap = ["1", "#fbd7d4", "#1a9641"]
    elif not cmap:
        # format: diagonal, non-significant, p<0.001, p<0.01, p<0.05
        cmap = ["1", "#fbd7d4", "#005a32", "#238b45", "#a1d99b"]

    if flat:
        for i in range(df.shape[0]):
            df.iat[i, i] = -1
        hax = heatmap(df, vmin=-1, vmax=1, cmap=ListedColormap(cmap), cbar=False, ax=ax, **kwargs)
        if not labels:
            hax.set_xlabel("")
            hax.set_ylabel("")
        return hax

    else:
        xc = df.values.copy()
        df[(xc < 0.001) & (xc >= 0)] = 1
        df[(xc < 0.01) & (xc >= 0.001)] = 2
        df[(xc < 0.05) & (xc >= 0.01)] = 3
        df[(xc >= 0.05)] = 0

        for i in range(df.shape[0]):
            df.iat[i, i] = -1

        if len(cmap) != 5:
            raise ValueError("Cmap list must contain 5 items")

        hax = heatmap(
            df,
            vmin=-1,
            vmax=3,
            cmap=ListedColormap(cmap),
            cbar=False,
            ax=ax,
            **kwargs,
        )
        if not labels:
            hax.set_xlabel("")
            hax.set_ylabel("")

        cbar_ax = hax.figure.add_axes(cbar_ax_bbox or (0.95, 0.35, 0.04, 0.3))
        cbar = ColorbarBase(
            cbar_ax,
            cmap=(ListedColormap(cmap[2:] + [cmap[1]])),
            norm=colors.NoNorm(),
            boundaries=[0, 1, 2, 3, 4],
        )
        cbar.set_ticks(
            list(np.linspace(0, 3, 4)),
            labels=["p < 0.001", "p < 0.01", "p < 0.05", "NS"],
        )

        cbar.outline.set_linewidth(1)
        cbar.outline.set_edgecolor("0.5")
        cbar.ax.tick_params(size=0)

        return hax, cbar


def _find_maximal_cliques(adj_matrix: DataFrame) -> List[Set]:
    """Wrapper function over the recursive Bron-Kerbosch algorithm.

    Will be used to find points that are under the same crossbar in critical
    difference diagrams.

    Parameters
    ----------
    adj_matrix : pandas.DataFrame
        Binary matrix with 1 if row item and column item do NOT significantly
        differ. Values in the main diagonal are not considered.

    Returns
    -------
    list[set]
        Largest fully connected subgraphs, represented as sets of indices of
        adj_matrix.

    Raises
    ------
    ValueError
        If the input matrix is empty or not symmetric.
        If the input matrix is not binary.

    """
    if (adj_matrix.index != adj_matrix.columns).any():
        raise ValueError("adj_matrix must be symmetric, indices do not match")
    if not adj_matrix.isin((0, 1)).values.all():
        raise ValueError("Input matrix must be binary")
    if adj_matrix.empty or not (adj_matrix.T == adj_matrix).values.all():
        raise ValueError("Input matrix must be non-empty and symmetric")

    vertices = list(adj_matrix.index)
    order = {vertex: i for i, vertex in enumerate(vertices)}
    adjacency = {
        vertex: {
            neighbor
            for neighbor, connected in zip(vertices, adj_matrix.loc[vertex].to_numpy())
            if connected and neighbor != vertex
        }
        for vertex in vertices
    }

    if len(vertices) == 1:
        return [{vertices[0]}]
    if all(len(adjacency[vertex]) == len(vertices) - 1 for vertex in vertices):
        return [set(vertices)]
    if all(not adjacency[vertex] for vertex in vertices):
        return [{vertex} for vertex in vertices]

    result = []
    _bron_kerbosch(
        current_clique=set(),
        candidates=set(vertices),
        visited=set(),
        adjacency=adjacency,
        order=order,
        result=result,
    )
    return result


def _bron_kerbosch(
    current_clique: Set,
    candidates: Set,
    visited: Set,
    adjacency: Dict,
    order: Dict,
    result: List[Set],
) -> None:
    """Recursive algorithm to find the maximal fully connected subgraphs.

    See [1]_ for more information.

    Parameters
    ----------
    current_clique : set
        A set of vertices known to be fully connected.
    candidates : set
        Set of vertices that could potentially be added to the clique.
    visited : set
        Set of vertices already known to be part of another previously explored
        clique, that is not current_clique.
    adjacency : dict
        Mapping from each vertex to its neighboring vertices.
    order : dict
        Mapping from each vertex to its input position for deterministic traversal.
    result : list[set]
        List where to append the maximal cliques.

    Returns
    -------
    None

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Bron%E2%80%93Kerbosch_algorithm
    """
    if not candidates and not visited:
        result.append(current_clique)
        return

    pivot = max(
        candidates | visited,
        key=lambda vertex: (len(candidates & adjacency[vertex]), -order[vertex]),
    )
    for v in sorted(candidates - adjacency[pivot], key=order.__getitem__):
        _bron_kerbosch(
            current_clique | {v},
            candidates & adjacency[v],
            visited & adjacency[v],
            adjacency,
            order,
            result,
        )
        candidates.remove(v)
        visited.add(v)


def critical_difference_diagram(
    ranks: Union[dict, Series],
    sig_matrix: DataFrame,
    *,
    cd: Optional[float] = None,
    alpha: float = 0.05,
    ax: Optional[Axes] = None,
    label_fmt_left: str = "{label} ({rank:.2g})",
    label_fmt_right: str = "({rank:.2g}) {label}",
    label_props: Optional[dict] = None,
    marker_props: Optional[dict] = None,
    elbow_props: Optional[dict] = None,
    crossbar_props: Optional[dict] = None,
    color_palette: Union[Dict[str, str], List, None] = None,
    text_h_margin: float = 0.01,
    left_only: bool = False,
    hue: Union[Dict, Series, None] = None,
    hue_order: Optional[List] = None,
) -> Dict[str, list]:
    """Plot a Critical Difference diagram from ranks and post-hoc results.

    The diagram arranges the average ranks of multiple groups on the x axis
    in order to facilitate performance comparisons between them. The groups
    that could not be statistically deemed as different are linked by a
    horizontal crossbar [1]_, [2]_.

    ::

                      rank markers
         X axis ---------O----O-------------------O-O------------O---------
                         |----|                   | |            |
                         |    |                   |---crossbar---|
                clf1 ----|    |                   | |            |---- clf3
                clf2 ---------|                   | |----------------- clf4
                                                  |------------------- clf5
                    |____|
                text_h_margin

    In the drawing above, the two crossbars indicate that clf1 and clf2 cannot
    be statistically differentiated, the same occurring between clf3, clf4 and
    clf5. However, clf1 and clf2 are each significantly lower ranked than clf3,
    clf4 and clf5.

    Parameters
    ----------
    ranks : dict or Series
        Indicates the rank value for each sample or estimator (as keys or index).

    sig_matrix : DataFrame
        The corresponding p-value matrix outputted by post-hoc tests that
        compare all pairs of groups, with indices matching the labels in the
        ranks argument.

    alpha : float, optional = 0.05
        Significance level. Default is 0.05.
        Values below this will be considered statistically different.

    ax : matplotlib.SubplotBase, optional
        The object in which the plot will be built. Gets the current Axes
        by default (if None is passed).

    cd : float, optional
        Critical difference value to be plotted as a horizontal line above the axis.

    label_fmt_left : str, optional
        The format string to apply to the labels on the left side. The keywords
        label and rank can be used to specify the sample/estimator name and
        rank value, respectively, by default '{label} ({rank:.2g})'.

    label_fmt_right : str, optional
        The same, but for the labels on the right side of the plot.
        By default '({rank:.2g}) {label}'.

    label_props : dict, optional
        Parameters to be passed to pyplot.text() when creating the labels,
        by default None.

    marker_props : dict, optional
        Parameters to be passed to pyplot.scatter() when plotting the rank
        markers on the axis, by default None.

    elbow_props : dict, optional
        Parameters to be passed to pyplot.plot() when creating the elbow lines,
        by default None. If a color is set here along with ``color_palette`` or
        ``hue``, markers and labels keep the palette colors.

    crossbar_props : dict, optional
        Parameters to be passed to pyplot.plot() when creating the crossbars
        that indicate lack of statistically significant difference. By default
        None.

    color_palette: dict or list, optional
        Parameters to be passed when you need specific colors for each category

    text_h_margin : float, optional
        Space between the text labels and the nearest vertical line of an
        elbow, by default 0.01.

    left_only: boolean, optional
        Set all labels in a single left-sided block instead of splitting them
        into two block, one for the left and one for the right.

    hue : dict or Series, optional
        Maps each estimator name (same keys/index as ``ranks``) to a group
        label. When provided, colors are assigned per group rather than per
        estimator. By default None.

    hue_order : list, optional
        Order of the group levels for color assignment. Must contain all
        unique values present in ``hue``. If None and ``hue`` is provided,
        the order is determined by the first appearance in ``hue``.
        By default None.

    Returns
    -------
    dict[str, list[matplotlib.Artist]]
        Lists of Artists created.

    Raises
    ------
    ValueError
        If ``sig_matrix`` only compares groups with a control, as returned by
        ``posthoc_dunnett``, ``posthoc_steel`` and ``posthoc_demsar``. Crossbars
        cannot show that two groups were not compared.

    Examples
    --------
    See the :doc:`/tutorial`.

    References
    ----------
    .. [1] Demšar, J. (2006). Statistical comparisons of classifiers over multiple
            data sets. The Journal of Machine learning research, 7, 1-30.

    .. [2] https://mirkobunse.github.io/CriticalDifferenceDiagrams.jl/stable/
    """
    not_compared = np.triu(sig_matrix.isna().to_numpy(), 1).any()
    if "control" in sig_matrix.attrs and not_compared:
        raise ValueError(
            "Crossbars need p-values for all pairs of groups, but these only compare groups "
            f"with the control {sig_matrix.attrs['control']!r}. Use a test that compares all "
            "pairs, or `sign_table` to show the significance against the control."
        )

    if hue is not None:
        hue = Series(hue)
        if set(hue.index) != set(Series(ranks).index):
            raise ValueError("hue index/keys must match ranks index/keys")

        unique_groups = hue.unique()
        if hue_order is None:
            hue_order = list(unique_groups)
        else:
            hue_order = list(hue_order)
            if not set(unique_groups).issubset(set(hue_order)):
                raise ValueError("hue_order must contain all unique values present in hue")

        if not color_palette:
            default_colors = pyplot.rcParams["axes.prop_cycle"].by_key()["color"]
            color_palette = {
                group: default_colors[i % len(default_colors)] for i, group in enumerate(hue_order)
            }
        elif isinstance(color_palette, list):
            if len(color_palette) < len(hue_order):
                raise ValueError(
                    "color_palette list must have at least as many colors as there are groups in hue"
                )
        elif isinstance(color_palette, dict):
            if not set(unique_groups).issubset(set(color_palette.keys())):
                raise ValueError("color_palette dict must contain all group names present in hue")
    else:
        ## check color_palette consistency
        if not color_palette or len(color_palette) == 0:
            pass
        elif isinstance(color_palette, Dict) and (
            (len(set(ranks.keys()) & set(color_palette.keys()))) == len(ranks)
        ):
            pass
        elif isinstance(color_palette, List) and (len(ranks) <= len(color_palette)):
            pass
        else:
            raise ValueError("color_palette keys are not consistent, or list size too small")

    elbow_props = normalize_kwargs(elbow_props, Line2D)
    marker_props = {"zorder": 3, **(marker_props or {})}
    label_props = {"verticalalignment": "center", **normalize_kwargs(label_props, Text)}
    crossbar_props = {
        "color": "k",
        "zorder": 3,
        "linewidth": 2,
        **normalize_kwargs(crossbar_props, Line2D),
    }

    ax = ax or pyplot.gca()
    ax.yaxis.set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.set_ticks_position("top")
    ax.spines["top"].set_position("zero")

    # lists of artists to be returned
    markers = []
    elbows = []
    labels = []
    crossbars = []

    # True if pairwise comparison is NOT significant
    adj_matrix = DataFrame(
        1 - sign_array(sig_matrix, alpha=alpha),
        index=sig_matrix.index,
        columns=sig_matrix.columns,
        dtype=bool,
    )

    ranks = Series(ranks).sort_values()  # Standardize if ranks is dict
    points_right: Series = ranks.iloc[
        len(ranks) :
    ]  # empty by default; reassigned below if not left_only
    if left_only:
        points_left = ranks
    else:
        split = (len(ranks) + 1) // 2
        points_left, points_right = (
            ranks.iloc[:split],
            ranks.iloc[split:],
        )
    # points_left, points_right = np.array_split(ranks.sort_values(), 2)

    # Sets of points under the same crossbar
    crossbar_sets = _find_maximal_cliques(adj_matrix)
    rank_values = ranks.to_dict()

    # Sort by lowest rank and filter single-valued sets
    crossbar_intervals = sorted(
        (
            (bar, min(rank_values[x] for x in bar), max(rank_values[x] for x in bar))
            for bar in crossbar_sets
            if len(bar) > 1
        ),
        key=lambda item: item[1],
    )

    # Create stacking of crossbars: for each level, try to fit the crossbar,
    # so that it does not intersect with any other in the level. If it does not
    # fit in any level, create a new level for it.
    crossbar_levels: list[list[tuple[float, float]]] = []
    for bar, low, high in crossbar_intervals:
        for level, intervals in enumerate(crossbar_levels):
            if not any(
                low <= other_high and other_low <= high for other_low, other_high in intervals
            ):
                ypos = -level - 1
                intervals.append((low, high))
                break
        else:
            ypos = -len(crossbar_levels) - 1
            crossbar_levels.append([(low, high)])

        # Sort bar members by rank value: `bar` is a set whose iteration
        # order is arbitrary, and drawing the points out of order makes the
        # crossbar zigzag instead of a straight horizontal line (issue #89).
        sorted_bar = sorted(bar, key=rank_values.__getitem__)
        crossbars.append(
            ax.plot(
                # Adding a separate line between each pair enables showing a
                # marker over each elbow with crossbar_props={'marker': 'o'}.
                [rank_values[i] for i in sorted_bar],
                [ypos] * len(sorted_bar),
                **crossbar_props,
            )
        )

    lowest_crossbar_ypos = -len(crossbar_levels)

    def plot_items(points, xpos, label_fmt, color_palette, label_props):
        """Plot each marker + elbow + label."""
        ypos = lowest_crossbar_ypos - 1
        for idx, (label, rank) in enumerate(points.items()):
            if not color_palette:
                color = None
            elif hue is not None:
                if hue_order is None:
                    raise RuntimeError("hue_order was not initialized for hue-based coloring")
                group = hue[label]
                color = (
                    color_palette[group]
                    if isinstance(color_palette, dict)
                    else color_palette[hue_order.index(group)]
                )
            else:
                color = color_palette[label if isinstance(color_palette, dict) else idx]

            elbow, *_ = ax.plot(
                [xpos, rank, rank],
                [ypos, ypos, 0],
                **{"color": color, **elbow_props},
            )
            elbows.append(elbow)
            curr_color = elbow.get_color() if color is None else color
            marker_color = {} if "c" in marker_props else {"color": curr_color}
            markers.append(ax.scatter(rank, 0, **{**marker_color, **marker_props}))
            labels.append(
                ax.text(
                    xpos,
                    ypos,
                    label_fmt.format(label=label, rank=rank),
                    **{"color": curr_color, **label_props},
                )
            )
            ypos -= 1

    def plot_cd(cd, label_props, crossbar_props):
        """Plot CD horizontal line and label above OX axis if CD is passed."""
        if cd is not None:
            x_start = ranks.iloc[0]
            ax.plot([x_start, x_start + cd], [0.5, 0.5], **crossbar_props)
            ax.text(x_start + cd / 2, 0.65, f"CD = {cd:.2g}", **label_props)

    plot_items(
        points_left,
        xpos=points_left.iloc[0] - text_h_margin,
        label_fmt=label_fmt_left,
        color_palette=color_palette,
        label_props={
            "horizontalalignment": "right",
            **label_props,
        },
    )

    if not points_right.empty:
        plot_items(
            points_right[::-1],
            xpos=points_right.iloc[-1] + text_h_margin,
            label_fmt=label_fmt_right,
            color_palette=color_palette[: len(ranks)][::-1]
            if (hue is None and isinstance(color_palette, list))
            else color_palette,
            label_props={"horizontalalignment": "left", **label_props},
        )

    plot_cd(
        cd,
        crossbar_props=crossbar_props,
        label_props={
            "horizontalalignment": "center",
            **label_props,
        },
    )

    return {
        "markers": markers,
        "elbows": elbows,
        "labels": labels,
        "crossbars": crossbars,
    }
