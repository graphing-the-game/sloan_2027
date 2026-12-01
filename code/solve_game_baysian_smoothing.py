#solve the penalty corner game via linear programming, sparse cells smoothed toward expert priors
#Marion Carr

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog

from clean_data import DATA, OUTPUT, DEFS
from word_tables import save_table

#k is how many corners the expert prior is worth
#k = 20 matches the sparse cutoff, so a cell with 20 corners weights the data and the experts equally
K = 20

#survey labels that are written differently in the data
SURVEY_DEFS = {'Reversed 3-1': '3-1 reverse'}
SURVEY_CALLS = {'Back to inserter': 'Back to Inserter'}

#well observed cells on the survey, used to check the experts and not as priors
CHECK_CELLS = [('3-1', 'Pass or slip to stick side'), ('3-1', 'Back to Inserter')]

#short names for the table
SHORT = {
    'Pass or slip to stick side': 'Pass/stick',
    'Pass or slip to glove side': 'Pass/glove',
    'Back to Inserter': 'BTI',
    'Opposite side insert': 'OSI',
}


#solve the game, rows are defense (minimizes) and columns are offense (maximizes)
def solve_nash(P):
    m, n = P.shape
    #offense: max v s.t. P @ p >= v, sum(p) = 1, p >= 0
    c = np.zeros(n + 1)
    c[-1] = -1
    A_eq = np.append(np.ones(n), 0).reshape(1, -1)
    res_off = linprog(c, A_ub=np.hstack([-P, np.ones((m, 1))]), b_ub=np.zeros(m),
                      A_eq=A_eq, b_eq=[1.0],
                      bounds=[(0, None)] * n + [(None, None)], method='highs')

    #defense: min w s.t. P^T @ q <= w, sum(q) = 1, q >= 0
    c = np.zeros(m + 1)
    c[-1] = 1
    A_eq = np.append(np.ones(m), 0).reshape(1, -1)
    res_def = linprog(c, A_ub=np.hstack([P.T, -np.ones((n, 1))]), b_ub=np.zeros(n),
                      A_eq=A_eq, b_eq=[1.0],
                      bounds=[(0, None)] * m + [(None, None)], method='highs')

    if not (res_off.success and res_def.success):
        raise RuntimeError('lp failed')

    return res_off.x[:n], res_def.x[:m], -res_off.fun


#read the survey, each (defence, call) cell maps to every experts answer as a probability
def load_survey(calls):
    survey = pd.read_excel(DATA / 'penalty_corner_survey.xlsx', sheet_name='Survey responses')
    answers = {}
    for col in survey.columns[1:]:
        defence, call = [x.strip() for x in col.split('—')]
        defence = SURVEY_DEFS.get(defence, defence)
        call = SURVEY_CALLS.get(call, call)
        answers[(DEFS.index(defence), calls.index(call))] = survey[col].values / 100
    return answers


#weight each expert by how close they got on the check cells (inverse mean absolute error)
def expert_weights(goals, counts, answers, calls):
    checks = [(DEFS.index(d), calls.index(c)) for d, c in CHECK_CELLS]
    #rows are check cells, columns are experts
    err = np.array([answers[ij] - goals[ij] / counts[ij] for ij in checks])
    w = 1 / np.abs(err).mean(axis=0)
    return w / w.sum()


#prior mean for every cell: weighted expert answer where we asked, overall goal rate everywhere else
def prior_means(goals, counts, answers, calls):
    m = np.full(goals.shape, goals.sum() / counts.sum())
    w = expert_weights(goals, counts, answers, calls)
    checks = [(DEFS.index(d), calls.index(c)) for d, c in CHECK_CELLS]
    for ij, a in answers.items():
        if ij not in checks:
            m[ij] = w @ a
    return m


#posterior mean of a beta(k m, k (1 - m)) prior after g goals in n corners
def posterior_P(goals, counts, m, k):
    return (goals + k * m) / (counts + k)


#one table cell listing a mix, biggest first
def mix_cell(labels, mix):
    lines = [f"{SHORT.get(labels[i], labels[i])} {mix[i] * 100:.1f}\\%"
             for i in np.argsort(-mix) if mix[i] > 0.0005]
    return r"\begin{tabular}[t]{@{}l@{}} " + r" \\ ".join(lines) + r" \end{tabular}"


#the same mix as plain lines for a word table
def mix_lines(labels, mix):
    return [f"{SHORT.get(labels[i], labels[i])} {mix[i] * 100:.1f}%"
            for i in np.argsort(-mix) if mix[i] > 0.0005]


#table 1 for the paper: posterior goal probability for each cell with its corner count, as word and latex
def make_payoff_table(goals, counts, m, calls, k):
    P = posterior_P(goals, counts, m, k)
    caption = (f'Estimated probability of a goal for each defense (rows) and offensive call (columns), '
               f'posterior mean with k = {k}. Number of corners in parentheses.')

    #.179 style probability with the corner count underneath
    cells = [[[f"{P[i, j]:.3f}".lstrip('0'), f"({counts[i, j]:,})"] for j in range(len(calls))]
             for i in range(len(DEFS))]

    #break pass/glove and pass/stick after the slash so they fit the column
    header = [['Defense']] + [SHORT.get(c, c).replace('/', '/\n').split('\n') for c in calls]
    rows = [[[DEFS[i]]] + cells[i] for i in range(len(DEFS))]
    save_table(OUTPUT / 'table1_payoff_matrix.docx', 'Table 1.', caption, header, rows,
               [1.1] + [0.77] * len(calls))

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "c" * len(calls) + "}",
        r"\toprule",
        "Defense & " + " & ".join(SHORT.get(c, c) for c in calls) + r" \\",
        r"\midrule",
    ]
    for i in range(len(DEFS)):
        lines.append(DEFS[i] + " & " + " & ".join(
            r"\begin{tabular}[t]{@{}c@{}} " + r" \\ ".join(cell) + r" \end{tabular}" for cell in cells[i]) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{" + caption.replace('k = ', '$k = ').replace(f'{k}.', f'{k}$.') + "}",
        r"\label{tab:payoff_matrix}",
        r"\end{table}",
        "",
    ]
    (OUTPUT / 'table1_payoff_matrix.tex').write_text("\n".join(lines))


#plot how the Nash equilibrium changes as the prior strength k changes, same layout as the alpha plot
def make_k_sensitivity_plot(goals, counts, m, calls, k_grid, outpath):
    off_mixes = []
    def_mixes = []
    for k in k_grid:
        off_mix, def_mix, value = solve_nash(posterior_P(goals, counts, m, k))
        off_mixes.append(off_mix)
        def_mixes.append(def_mix)
    off_mixes = np.asarray(off_mixes)
    def_mixes = np.asarray(def_mixes)

    fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)

    for j, call in enumerate(calls):
        axes[0].plot(k_grid, 100 * off_mixes[:, j], label=SHORT.get(call, call))
    axes[0].axvline(K, linestyle='--', linewidth=1)
    axes[0].set_ylabel('Equilibrium probability (%)')
    axes[0].set_title('Offense equilibrium mix')
    axes[0].legend(fontsize=8, ncol=2)

    for j, defence in enumerate(DEFS):
        axes[1].plot(k_grid, 100 * def_mixes[:, j], label=defence)
    axes[1].axvline(K, linestyle='--', linewidth=1)
    axes[1].set_xlabel(r'Prior strength $k$ (corners the expert prior is worth)')
    axes[1].set_ylabel('Equilibrium probability (%)')
    axes[1].set_title('Defense equilibrium mix')
    axes[1].legend(fontsize=8, ncol=2)

    fig.suptitle('Nash equilibrium sensitivity to prior strength')
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)


#solve the game for one k and build its latex table
def make_table(goals, counts, m, calls, obs_off, obs_def, k):
    P = posterior_P(goals, counts, m, k)
    off_mix, def_mix, value = solve_nash(P)

    #goal rate under each scenario
    rates = [
        obs_def @ P @ obs_off,  # observed
        obs_def @ P @ off_mix,  # nash offense only
        def_mix @ P @ obs_off,  # nash defense only
        value,                  # nash equilibrium
    ]

    same = r"\begin{tabular}[t]{@{}l@{}} (unchanged) \end{tabular}"
    goal_cells = [f"{rates[0] * 100:.1f}\\%"] + [
        f"{r * 100:.1f}\\% (${(r / rates[0] - 1) * 100:+.1f}\\%$)" for r in rates[1:]]

    #same table as a word doc to paste into the paper
    word_rates = [[f"{rates[0] * 100:.1f}%"]] + [
        [f"{r * 100:.1f}% ({(r / rates[0] - 1) * 100:+.1f}%)"] for r in rates[1:]]
    save_table(OUTPUT / 'results_table_bayes.docx', 'Table 2.',
               f'Nash equilibrium results. Payoff matrix entries are posterior means under a Beta prior worth '
               f'k = {k} corners, centred on the expert estimate for surveyed cells and on the overall goal rate '
               f'elsewhere. "Nash offense only" applies the offensive Nash mix against the observed defensive mix, '
               f'and vice versa. Percentage changes are relative to the observed goal rate.',
               [[''], ['Observed'], ['Nash offense only'], ['Nash defense only'], ['Nash equilibrium']],
               [[['Offense'], mix_lines(calls, obs_off), mix_lines(calls, off_mix), ['(unchanged)'], mix_lines(calls, off_mix)],
                [['Defense'], mix_lines(DEFS, obs_def), ['(unchanged)'], mix_lines(DEFS, def_mix), mix_lines(DEFS, def_mix)],
                [['Goal rate']] + word_rates],
               [0.85, 1.4, 1.3, 1.45, 1.5], center=False)

    return "\n".join([
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lllll}",
        r"\toprule",
        r" & Observed & Nash offense only & Nash defense only & Nash equilibrium \\",
        r"\midrule",
        r"Offense $\sigma^{O}$ &",
        mix_cell(calls, obs_off) + " &",
        mix_cell(calls, off_mix) + " &",
        same + " &",
        mix_cell(calls, off_mix) + r" \\",
        r"\midrule",
        r"Defense $\sigma^{D}$ &",
        mix_cell(DEFS, obs_def) + " &",
        same + " &",
        mix_cell(DEFS, def_mix) + " &",
        mix_cell(DEFS, def_mix) + r" \\",
        r"\midrule",
        "Goal Rate & " + " & ".join(goal_cells) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Nash equilibrium results. Payoff matrix entries are posterior means under a "
        f"Beta prior worth $k = {k}$ corners, centred on the expert estimate "
        r"(experts weighted by inverse mean error on two check questions) for surveyed sparse "
        r"cells and on the overall goal rate elsewhere. Defences are grouped by final formation: ``3-1'' pools "
        r"``3-1 to 3-1'' and ``2-2 to 3-1'' (standard and reverse), ``2-2'' pools every set ending "
        r"in 2-2; ``3 man defense'' is excluded. ``Nash offense only'' applies "
        r"the offensive Nash mix against the observed defensive mix, and vice versa. Percentage "
        r"changes are relative to observed goal rate.}",
        f"\\label{{tab:results_bayes_k{k}}}",
        r"\end{table}",
        "",
    ])


if __name__ == '__main__':
    df = pd.read_excel(DATA / 'corners_cleaned.xlsx')

    calls = sorted(df['call'].unique())

    #goals and corners for each (defence, call)
    goals = pd.crosstab(df['def_group'], df['call'], values=df['is_goal'], aggfunc='sum')
    goals = goals.reindex(index=DEFS, columns=calls).fillna(0).values
    counts = pd.crosstab(df['def_group'], df['call']).reindex(index=DEFS, columns=calls, fill_value=0).values

    #observed mixes
    obs_off = df['call'].value_counts(normalize=True).reindex(calls, fill_value=0).values
    obs_def = df['def_group'].value_counts(normalize=True).reindex(DEFS, fill_value=0).values

    answers = load_survey(calls)
    print(f"expert weights: {np.round(expert_weights(goals, counts, answers, calls), 3)}")

    m = prior_means(goals, counts, answers, calls)
    (OUTPUT / 'results_table_bayes.tex').write_text(make_table(goals, counts, m, calls, obs_off, obs_def, K))
    make_payoff_table(goals, counts, m, calls, K)

    #k robustness plot, run past 40 so the shift toward opposite side insert is visible
    make_k_sensitivity_plot(goals, counts, m, calls, np.linspace(1, 100, 100), OUTPUT / 'k_sensitivity.png')
