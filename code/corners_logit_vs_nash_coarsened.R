# same analysis as corners_logit_vs_nash.R, but defences can be coarsened to the final formation
# usage: Rscript corners_logit_vs_nash_final_def.R <path to corners.csv> [final|orig]
# final (default): 3-1 to 3-1 and 2-2 to 3-1 (+reverse) -> 3-1, 3-1 to 3-1 reverse -> 3-1 reverse,
#                  3-1 to 2-2 and 2-2 to 2-2 (low/high) -> 2-2

# reads the csv path and scheme from the command line. in rstudio there are no args so it falls back to
# corners.csv and 'final'.
args   <- commandArgs(trailingOnly = TRUE)
csv    <- if (length(args) >= 1) args[1] else "corners_cleaned.csv" # change this to data file if needed
scheme <- if (length(args) >= 2) args[2] else "final"

# lookup for the 'final' scheme. the defence column is 'initial to final', this maps each one to the formation
# they end up in. the (+reverse) in the header means 2-2 to 3-1 reverse goes to plain 3-1 here, so double check
# that 'reverse' means the same thing in 2-2 to 3-1 reverse and 3-1 to 3-1 reverse.
def_final <- c(
  "3-1 to 3-1"         = "3-1",
  "2-2 to 3-1"         = "3-1",
  "2-2 to 3-1 reverse" = "3-1",
  "3-1 to 3-1 reverse" = "3-1 reverse",
  "3-1 to 2-2 low"     = "2-2",
  "3-1 to 2-2 high"    = "2-2",
  "2-2 to 2-2 low"     = "2-2",
  "2-2 to 2-2 high"    = "2-2"
)

# packages
# _________________________________________

# sandwich and lmtest give the game-clustered standard errors, glmnet is the ridge logit (model B),
# lpSolve solves the minimax game. tidyverse is everything else.
library(tidyverse)
library(sandwich)
library(lmtest)
library(glmnet)
library(lpSolve)


# data prep
# _________________________________________

# keep only corners that are fully observed and have a matched elo, then build what the logit uses.
# the defence recode (scheme) happens first so everything after it only sees the coarsened formations.
# elo_diff is offense elo minus defense elo in units of 100, so the OR reads as 'per 100 elo'.
# corner_n is the corner number capped at 6 so a long tail of late corners does not dominate.
# call and defence are ordered by how often they show up, so the baseline (reference level) is the most
# common one. the drop_na at the end throws out the few rows missing quarter, trap, etc. so glm and
# model.matrix see the same rows (without it the matrix build errors on a row mismatch).
dat <- read_csv(csv, na = c("", "NA")) %>%
  # recode defence before anything else. formations not in the lookup (Other, 3 man defense, Double runner)
  # keep their name through coalesce. pass 'orig' to skip this and keep all the original formations.
  mutate(defence = if (scheme == "final")
    coalesce(unname(def_final[defence]), defence) else defence) %>%
  filter(observation_status == "complete", elo_match_status == "matched") %>%
  filter(!is.na(call), !is.na(defence), !is.na(is_goal)) %>%
  # Error is a failed insertion and Other is a bucket, neither is a call the offense picks, so they go before anything is built
  filter(!call %in% c("Error", "Other")) %>%
  mutate(
    elo_diff = (offensive_team_pregame_elo - defensive_team_pregame_elo) / 100,
    corner_n = pmin(corner_number, 6),
    call     = fct_infreq(factor(call)),
    defence  = fct_infreq(factor(defence)),
    # trap, zone, quarter and score_state go in as categories, not numbers
    across(c(trap, zone, quarter, score_state), ~ factor(.x))
  ) %>%
  # rare trap / zone levels (under 100 corners) get lumped into Other so they cannot separate in the glm
  # (zone = Error was giving an OR near 0) or go missing from a cv fold
  mutate(trap = fct_lump_min(trap, 100),
         zone = fct_lump_min(zone, 100)) %>%
  drop_na(is_goal, call, defence, trap, zone, quarter, score_state,
          corner_n, elo_diff) %>%
  droplevels()

acts_o <- levels(dat$call)
acts_d <- levels(dat$defence)
state_terms <- "trap + zone + quarter + score_state + corner_n + elo_diff"

cat("N corners:", nrow(dat), "| games:", n_distinct(dat$game_id), "\n")


# cell counts
# _________________________________________

# how many corners sit in each defence x offense cell. this is the table that shows how lopsided the
# data is (almost everything is in the biggest defence row). we reuse n_cell for the laplace matrix below.
n_cell <- unclass(xtabs(~ defence + call, dat))
print(n_cell)


# model A: main effects logit, clustered by game
# _________________________________________

# main effects logit for P(goal): one effect per call, one per defence, plus the state controls.
# corners in the same game are not independent, so vcovCL clusters the standard errors by game.
# orA turns the coefficients into odds ratios with 95% cis and p-values. an OR above 1 means higher odds
# of a goal than the baseline level (the most common call / defence).
form_A <- as.formula(paste("is_goal ~ call + defence +", state_terms))
mA <- glm(form_A, family = binomial, data = dat)

vcA <- vcovCL(mA, cluster = dat$game_id)
ct  <- coeftest(mA, vcov. = vcA)
ci  <- coefci(mA, vcov. = vcA)

orA <- tibble(term = names(coef(mA)),
              OR   = exp(coef(mA)),
              lo   = exp(ci[, 1]),
              hi   = exp(ci[, 2]),
              p    = ct[, 4])
print(orA, n = Inf)


# model A: adjusted goal rates
# _________________________________________

# odds ratios are awkward to line up against the nash table, so this puts everything back on goal rate.
# for each action we set every corner to that action, predict, and average (g-computation). the result is
# the goal rate for that action holding zone, trap, elo, etc. at what we actually saw.
adj_rate <- function(fit, var, levs) {
  sapply(levs, function(l) {
    tmp <- dat
    tmp[[var]] <- factor(l, levels = levs)
    mean(predict(fit, newdata = tmp, type = "response"))
  })
}

cat("\nAdjusted goal rate by offense action:\n")
print(round(100 * adj_rate(mA, "call", acts_o), 1))
cat("\nAdjusted goal rate by defense action:\n")
print(round(100 * adj_rate(mA, "defence", acts_d), 1))


# model B: ridge logit with penalized offense x defense cells
# _________________________________________

# model A plus a separate effect for every offense x defense cell. there are way too many cells for the data
# so they get a ridge penalty that pulls them toward zero. penalty.factor 0 = main effects and controls are
# not shrunk, 1 = the cell columns get shrunk. folds are assigned by game so a game is never split across
# train and test. if lambda.min equals the largest lambda on the path, cv wanted every interaction shrunk
# to about zero, which means the additive model (model A) is what the data supports.
build_X <- function(d) {
  main <- model.matrix(as.formula(paste("~ call + defence +", state_terms)), d)[, -1]
  cell <- model.matrix(~ 0 + call:defence, d)
  X <- cbind(main, cell)
  attr(X, "n_main") <- ncol(main)
  X
}

X  <- build_X(dat)
nm <- attr(X, "n_main")
pf <- c(rep(0, nm), rep(1, ncol(X) - nm))

set.seed(1)
games <- unique(dat$game_id)
fold_of_game <- setNames(sample(rep(1:10, length.out = length(games))), games)
foldid <- unname(fold_of_game[as.character(dat$game_id)])

cvB <- cv.glmnet(X, dat$is_goal, family = "binomial", alpha = 0,
                 penalty.factor = pf, foldid = foldid,
                 standardize = FALSE, type.measure = "deviance")
# lambda that minimized cv deviance. we print the 1se and the top of the path too to see where it landed
lam <- cvB$lambda.min
cat("lambda.min:", cvB$lambda.min, "| lambda.1se:", cvB$lambda.1se,
    "| largest lambda in path:", max(cvB$lambda), "\n")


# model B: g-computation payoff matrix
# _________________________________________

# same idea as the adjusted rates but for every (defence, offense) pair, which fills in the full payoff
# matrix. a cell with no data still gets a prediction from the main effects, which is the reason to use
# a model here instead of raw cell rates.
gcomp_matrix <- function(fit, lam) {
  P <- matrix(NA_real_, length(acts_d), length(acts_o),
              dimnames = list(acts_d, acts_o))
  for (dd in acts_d) for (oo in acts_o) {
    tmp <- dat
    tmp$call    <- factor(oo, levels = acts_o)
    tmp$defence <- factor(dd, levels = acts_d)
    P[dd, oo] <- mean(predict(fit, newx = build_X(tmp), s = lam, type = "response"))
  }
  P
}
P_ridge <- gcomp_matrix(cvB$glmnet.fit, lam)


# LP solver
# _________________________________________

# solves the zero-sum game. rows are defence (minimizes goal prob), columns are offense (maximizes).
# the first lp finds the offense mix p that maximizes the worst case over defence rows, the second finds
# the defence mix q that minimizes the best case over offense columns. both give the same game value v.
# obs_p and obs_q are the mixes teams actually used. report() prints the game value, how observed play
# does on the same matrix, what each side gains by playing nash against the other side's observed play,
# and the equilibrium mixes (anything under 0.5% is hidden).
solve_game <- function(P) {
  m <- nrow(P); n <- ncol(P)
  off <- lp("max", c(rep(0, n), 1),
            rbind(cbind(-P, 1), c(rep(1, n), 0)),
            c(rep("<=", m), "="), c(rep(0, m), 1))
  def <- lp("min", c(rep(0, m), 1),
            rbind(cbind(t(P), -1), c(rep(1, m), 0)),
            c(rep("<=", n), "="), c(rep(0, n), 1))
  list(p = setNames(off$solution[1:n], colnames(P)),
       q = setNames(def$solution[1:m], rownames(P)),
       v = off$solution[n + 1])
}

# observed mixes: what share of corners used each call / defence
obs_p <- setNames(as.numeric(prop.table(table(dat$call))[acts_o]), acts_o)
obs_q <- setNames(as.numeric(prop.table(table(dat$defence))[acts_d]), acts_d)

report <- function(P, label) {
  s <- solve_game(P)
  cat("\n=====", label, "=====\n")
  cat("Game value:                 ", round(100 * s$v, 2), "%\n")
  cat("Observed play (same matrix):", round(100 * sum(obs_q * (P %*% obs_p)), 2), "%\n")
  cat("Nash offense vs obs defense:", round(100 * sum(obs_q * (P %*% s$p)), 2), "%\n")
  cat("Nash defense vs obs offense:", round(100 * sum((s$q %*% P) * obs_p), 2), "%\n")
  cat("Offense equilibrium mix (%):\n"); print(round(100 * s$p[s$p > 0.005], 1))
  cat("Defense equilibrium mix (%):\n"); print(round(100 * s$q[s$q > 0.005], 1))
  invisible(s)
}


# laplace matrix vs ridge matrix
# _________________________________________

# the matrix from the paper: goals / corners per cell, smoothed with a laplace prior (alpha = 0.2).
# we run the same report on it and on the ridge matrix so the two can be compared side by side.
g_cell <- unclass(xtabs(is_goal ~ defence + call, dat))
P_lap  <- (g_cell + 0.2) / (n_cell + 0.4)

s_lap   <- report(P_lap,   "Laplace alpha = 0.2")
s_ridge <- report(P_ridge, "Ridge logit g-computation (Model B)")


# eval data prep
# _________________________________________

# from here on dat is split into two versions for the evals. dat_u keeps every defence (the permutation and
# wald tests need the individual formations). dat_l lumps defences with fewer than 150 corners into
# 'Rare defence' (used for cv, model B and the bootstrap). with the 'final' scheme a lot of the small
# formations are already merged, so this lumps less.
dat_u <- dat
dat_l <- dat %>%
  mutate(defence = fct_lump_min(defence, 150, other_level = "Rare defence")) %>%
  droplevels()

print(table(dat_l$defence))


# out-of-sample fit: 10-fold CV by game
# _________________________________________

# does each block of variables help predict corners in games the model has not seen? folds_for puts whole
# games into folds. oof_glm refits each glm without one fold and predicts that fold (out of fold predictions),
# oof_ridge does the same for model B at a few fixed lambdas (big lambda = basically additive, small =
# interactions mostly free). we repeat with 3 different fold splits and average so one lucky split
# does not decide anything.
folds_for <- function(d, k, seed) {
  set.seed(seed)
  g <- unique(d$game_id)
  f <- setNames(sample(rep(1:k, length.out = length(g))), g)
  unname(f[as.character(d$game_id)])
}

oof_glm <- function(form, d, foldid) {
  p <- numeric(nrow(d))
  for (k in unique(foldid)) {
    tr  <- foldid != k
    fit <- suppressWarnings(glm(as.formula(form), binomial, d[tr, ]))
    p[!tr] <- suppressWarnings(predict(fit, d[!tr, ], type = "response"))
  }
  p
}

X_l <- build_X(dat_l)
nm  <- attr(X_l, "n_main")
pf  <- c(rep(0, nm), rep(1, ncol(X_l) - nm))
lams <- c(20, 5, 1, 0.3, 0.1)

oof_ridge <- function(X, y, foldid, lams) {
  out <- matrix(NA_real_, nrow(X), length(lams))
  for (k in unique(foldid)) {
    tr  <- foldid != k
    fit <- glmnet(X[tr, ], y[tr], family = "binomial", alpha = 0, lambda = lams,
                  penalty.factor = pf, standardize = FALSE)
    out[!tr, ] <- predict(fit, X[!tr, ], s = lams, type = "response")
  }
  out
}

forms <- c(
  "m0 intercept"         = "is_goal ~ 1",
  "m1 elo only"          = "is_goal ~ elo_diff",
  "m2 state"             = paste("is_goal ~", state_terms),
  "m3 state+offense"     = paste("is_goal ~ call +", state_terms),
  "m4 state+off+def (A)" = paste("is_goal ~ call + defence +", state_terms)
)
b_names <- paste0("B lambda=", lams)
model_names <- c(names(forms), b_names)

reps <- 3
y <- dat_l$is_goal
preds <- setNames(replicate(length(model_names), matrix(NA_real_, nrow(dat_l), reps),
                            simplify = FALSE), model_names)
for (r in 1:reps) {
  fid <- folds_for(dat_l, 10, r)
  for (m in names(forms)) preds[[m]][, r] <- oof_glm(forms[[m]], dat_l, fid)
  pr <- oof_ridge(X_l, y, fid, lams)
  for (j in seq_along(lams)) preds[[b_names[j]]][, r] <- pr[, j]
}

# clip keeps predictions off exactly 0 or 1 so the log loss does not blow up
clip <- function(p) pmin(pmax(p, 1e-6), 1 - 1e-6)
ll   <- function(p) -(y * log(clip(p)) + (1 - y) * log(1 - clip(p)))
auc  <- function(p) {
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
loss <- sapply(preds, function(P) rowMeans(apply(P, 2, ll)))

paired <- function(ref) {
  t(sapply(model_names, function(m) {
    d   <- loss[, m] - loss[, ref]
    fit <- lm(d ~ 1)
    se  <- sqrt(vcovCL(fit, cluster = dat_l$game_id)[1, 1])
    c(diff = unname(coef(fit)), se = se, z = unname(coef(fit)) / se)
  }))
}

# one row per model: log loss, brier, auc, averaged over the 3 fold splits
ladder <- tibble(
  model   = model_names,
  logloss = colMeans(loss),
  brier   = sapply(preds, function(P) mean(apply(P, 2, function(p) (y - p)^2))),
  auc     = sapply(preds, function(P) mean(apply(P, 2, auc)))
)
print(ladder, n = Inf)
# diff vs state only (does offense / defence / interactions add anything past the controls?)
print(round(paired("m2 state"), 5))
# diff vs model A (do any of the model B lambdas beat model A?)
print(round(paired("m4 state+off+def (A)"), 5))


# calibration of model A
# _________________________________________

# bins the out of fold predictions into deciles and compares predicted vs actual goal rate. the calibration
# slope is from regressing the outcome on the logit of the prediction: 1 is perfect, below 1 means the
# predictions are too spread out (overfit).
p4 <- rowMeans(preds[["m4 state+off+def (A)"]])
cal <- tibble(y = y, p = p4) %>%
  mutate(bin = ntile(p, 10)) %>%
  group_by(bin) %>%
  summarise(n = n(), predicted = mean(p), observed = mean(y), .groups = "drop")
print(cal)

slope_fit <- glm(y ~ qlogis(clip(p4)), family = binomial)
cat("Calibration slope:", round(coef(slope_fit)[2], 3), "\n")


# joint tests: offense and defense blocks
# _________________________________________

# wald test that drops all the call terms, then all the defence terms, with game-clustered se's. this asks
# whether the block matters at all instead of reading single coefficients. dat_u has every defence including
# ones with very few corners, so treat these p-values as rough.
mA_u <- glm(form_A, binomial, dat_u)
vc_u <- function(x) vcovCL(x, cluster = dat_u$game_id)

for (t in c("call", "defence")) {
  w <- waldtest(mA_u, as.formula(paste(". ~ . -", t)), vcov = vc_u, test = "Chisq")
  cat(sprintf("%-8s Chisq = %6.2f  df = %d  p = %.4g\n",
              t, w$Chisq[2], abs(w$Df[2]), w$`Pr(>Chisq)`[2]))
}


# interaction test: most common defence vs other defences, crossed with call
# _________________________________________

# collapses defence to the most common one (levels(defence)[1], the baseline) vs everything else and tests
# whether the call effects differ between the two (call * def_bin vs call + def_bin). with data this
# lopsided it is the best powered way to look for matchup effects.
d_int <- dat_u %>%
  mutate(def_bin = factor(ifelse(defence == levels(defence)[1], "base", "alt")))
m_add <- glm(as.formula(paste("is_goal ~ call + def_bin +", state_terms)), binomial, d_int)
m_int <- glm(as.formula(paste("is_goal ~ call * def_bin +", state_terms)), binomial, d_int)
print(waldtest(m_int, m_add,
               vcov = function(x) vcovCL(x, cluster = d_int$game_id),
               test = "Chisq"))


# permutation test: defence formation
# _________________________________________

# checks whether the best-looking formation is more extreme than what chance would give. we shuffle defence
# within game and attacking team (same opponent, same game, so elo and team effects stay fixed), refit
# model A, and record (1) the most favourable defence coefficient and (2) the likelihood ratio for adding
# defence. 500 shuffles gives the null. p is the share of shuffles that look at least as good as the real
# data. dev0 is the deviance of the model without defence, which does not change between shuffles.
def_stat <- function(d, dev0) {
  fit <- glm(form_A, binomial, d)
  cf  <- coef(fit)[grep("^defence", names(coef(fit)))]
  c(min_coef = min(0, cf, na.rm = TRUE), lr = dev0 - deviance(fit))
}
dev0 <- deviance(glm(as.formula(paste("is_goal ~ call +", state_terms)), binomial, dat_u))
obs  <- def_stat(dat_u, dev0)

set.seed(1)
B <- 500
perm <- t(replicate(B, {
  d <- dat_u %>%
    group_by(game_id, offensive_team_id) %>%
    mutate(defence = defence[sample.int(n())]) %>%
    ungroup()
  def_stat(d, dev0)
}))

cat("Observed most favourable log-odds coef:", round(obs["min_coef"], 3),
    "| permutation median:", round(median(perm[, "min_coef"]), 3),
    "| p =", mean(perm[, "min_coef"] <= obs["min_coef"]), "\n")
cat("Observed LR for defence block:", round(obs["lr"], 2),
    "| permutation median:", round(median(perm[, "lr"]), 2),
    "| p =", mean(perm[, "lr"] >= obs["lr"]), "\n")


# game bootstrap: best defence and best offensive call
# _________________________________________

# resamples whole games with replacement, refits model A, and records which defence has the lowest
# coefficient (best for the defense) and which call has the highest (best for the offense). the tables at
# the end are how often each one wins across 500 resamples, so it is a stability check. the baseline level
# goes in as a 0 since every other coefficient is relative to it.
# this runs on dat_l (defences lumped) on purpose. a rare formation with zero goals in a resample sends its
# coefficient way negative and it 'wins' for the wrong reason.
def_names <- paste0("defence", levels(dat_l$defence)[-1])
off_names <- paste0("call",    levels(dat_l$call)[-1])
by_game   <- split(dat_l, dat_l$game_id)

boot <- lapply(1:500, function(i) {
  d  <- do.call(rbind, by_game[sample(names(by_game), replace = TRUE)])
  cf <- coef(suppressWarnings(glm(form_A, binomial, d)))
  list(def = cf[def_names], off = cf[off_names])
})
bd <- do.call(rbind, lapply(boot, `[[`, "def")); colnames(bd) <- levels(dat_l$defence)[-1]
bo <- do.call(rbind, lapply(boot, `[[`, "off")); colnames(bo) <- levels(dat_l$call)[-1]

base_def <- matrix(0, nrow(bd), 1, dimnames = list(NULL, levels(dat_l$defence)[1]))
best_def <- apply(cbind(base_def, bd), 1, function(r) names(which.min(r)))
# Sweep is the offense baseline so it goes in as the 0
best_off <- apply(cbind(Sweep = 0, bo),        1, function(r) names(which.max(r)))

print(round(sort(table(best_def) / length(best_def), decreasing = TRUE), 3))
print(round(sort(table(best_off) / length(best_off), decreasing = TRUE), 3))
