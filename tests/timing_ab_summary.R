## timing_ab_summary.R: fastest time per row over the rounds of timing_ab.sh.
label <- commandArgs(trailingOnly = TRUE)[[1]]
fastest <- function(arm) {
  files <- list.files(
    "tests", pattern = sprintf("^timing_ab_%s_%s_[0-9]+\\.rds$", label, arm),
    full.names = TRUE
  )
  runs <- lapply(files, readRDS)
  result <- runs[[1]][c("what", "setting", "iterations")]
  result$seconds <- do.call(pmin, lapply(runs, `[[`, "min_seconds"))
  result
}
base <- fastest("base")
candidate <- fastest("candidate")
stopifnot(identical(base$what, candidate$what),
          identical(base$setting, candidate$setting))
summary_table <- data.frame(
  what = base$what,
  setting = base$setting,
  base_seconds = base$seconds,
  candidate_seconds = candidate$seconds,
  speedup = round(base$seconds / candidate$seconds, 2),
  same_iterations = mapply(identical, base$iterations, candidate$iterations)
)
saveRDS(summary_table, file.path("tests", sprintf("timing_ab_%s_summary.rds", label)))
options(width = 160)
print(summary_table[order(summary_table$what), ], row.names = FALSE)
