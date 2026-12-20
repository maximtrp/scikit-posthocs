# Recompute the expected values in pmcmrplus_references.json:
#   Rscript tests/pmcmrplus_references.R tests/pmcmrplus_references.json
suppressMessages({
  library(PMCMRplus)
  library(jsonlite)
})

path <- commandArgs(TRUE)[1]
designs <- fromJSON(path, simplifyDataFrame = FALSE, simplifyMatrix = FALSE)

# P-values of the pairs (1, 2), (1, 3), ..., (k - 1, k).
pairs <- function(test) test$p.value[lower.tri(test$p.value, diag = TRUE)]
p_and_statistic <- function(test) unname(c(test$p.value, test$statistic))

expected_values <- function(design) {
  samples <- lapply(design$samples, unlist)
  x <- unlist(samples)
  g <- factor(rep(seq_along(samples), lengths(samples)))
  blocks <- do.call(rbind, lapply(design$blocks, unlist))
  y <- c(blocks)
  group <- factor(c(col(blocks)))
  block <- factor(c(row(blocks)))
  incomplete <- lapply(design$incomplete, unlist)
  incomplete <- list(incomplete$value, factor(incomplete$group), factor(incomplete$block))
  sides <- c("two.sided", "greater", "less")
  by_side <- function(name, sides, f) setNames(lapply(sides, f), paste(name, sides))

  c(
    list(
      conover = pairs(kwAllPairsConoverTest(x, g, p.adjust.method = "none")),
      dunn = pairs(kwAllPairsDunnTest(x, g, p.adjust.method = "none")),
      nemenyi_chi = pairs(kwAllPairsNemenyiTest(x, g, dist = "Chisquare")),
      nemenyi_tukey = pairs(kwAllPairsNemenyiTest(x, g, dist = "Tukey")),
      vanwaerden = pairs(vanWaerdenAllPairsTest(x, g, p.adjust.method = "none")),
      dscf = pairs(dscfAllPairsTest(x, g)),
      median = pairs(medianAllPairsTest(x, g, p.adjust.method = "none")),
      lsd = pairs(lsdTest(x, g)),
      scheffe = pairs(scheffeTest(x, g)),
      tukey = pairs(tukeyTest(x, g)),
      snk = pairs(snkTest(x, g)),
      duncan = pairs(duncanTest(x, g)),
      games_howell = pairs(gamesHowellTest(x, g)),
      dunnett_t3 = pairs(dunnettT3Test(x, g)),
      tamhane = pairs(tamhaneT2Test(x, g)),
      tamhane_pooled_df = pairs(tamhaneT2Test(x, g, welch = FALSE)),
      ttest = pairs(pairwise.t.test(x, g, "none", pool.sd = FALSE, var.equal = TRUE)),
      ttest_welch = pairs(pairwise.t.test(x, g, "none", pool.sd = FALSE)),
      ttest_pooled = pairs(pairwise.t.test(x, g, "none")),
      mackwolfe = p_and_statistic(mackWolfeTest(x, g, p = design$peak + 1)),
      hartley = p_and_statistic(hartleyTest(x, g)),
      median_omnibus = p_and_statistic(medianTest(x, g)),
      nemenyi_friedman = pairs(frdAllPairsNemenyiTest(y, group, block)),
      conover_friedman = pairs(frdAllPairsConoverTest(y, group, block, "none")),
      conover_friedman_single_step = pairs(frdAllPairsConoverTest(y, group, block, "single-step")),
      siegel_friedman = pairs(frdAllPairsSiegelTest(y, group, block, "none")),
      miller_friedman = pairs(frdAllPairsMillerTest(y, group, block)),
      quade = pairs(quadeAllPairsTest(y, group, block, "TDist", "none")),
      durbin = pairs(durbinAllPairsTest(y, group, block, "none")),
      durbin_incomplete = pairs(do.call(durbinAllPairsTest, c(incomplete, "none"))),
      durbin_omnibus = p_and_statistic(do.call(durbinTest, incomplete)),
      page_greater = p_and_statistic(pageTest(y, group, block, alternative = "greater")),
      grubbs = grubbsTest(design$outliers, alternative = "two.sided")$p.value,
      gesd = gesdTest(design$outliers, 4)$p.value
    ),
    by_side("dunnett", sides[-1], function(side) c(dunnettTest(x, g, alternative = side)$p.value)),
    by_side("jonckheere", sides, function(side) {
      p_and_statistic(jonckheereTest(x, g, alternative = side, continuity = TRUE))
    }),
    by_side("demsar", sides, function(side) {
      c(frdManyOneDemsarTest(y, group, block, alternative = side, p.adjust.method = "none")$p.value)
    })
  )
}

for (i in seq_along(designs)) {
  designs[[i]]$expected <- suppressWarnings(lapply(expected_values(designs[[i]]), signif, 12))
}
write_json(designs, path, digits = NA, auto_unbox = FALSE, na = "null")
