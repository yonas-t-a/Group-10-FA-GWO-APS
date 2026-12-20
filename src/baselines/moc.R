# Model-free worker. Only the parent can answer a prediction request.
suppressPackageStartupMessages(library(counterfactuals))
stopifnot(packageVersion("counterfactuals") == "1.0.0")
data.table::setDTthreads(1L)
cfg <- jsonlite::read_json("input.json", simplifyVector = FALSE)
set.seed(cfg$seed)
data <- read.csv("data.csv", colClasses = "character", check.names = FALSE, na.strings = NULL)
for (n in names(data)) {
  s <- cfg$specs[[n]]
  data[[n]] <- if (!is.null(s$levels)) {
    factor(data[[n]], levels = as.character(unlist(s$levels)), ordered = isTRUE(s$ordinal))
  } else if (s$precision == 0) {
    as.integer(data[[n]])
  } else {
    as.numeric(data[[n]])
  }
}
stopifnot(!anyNA(data))
x <- data[1, , drop = FALSE]
train <- data[-1, , drop = FALSE]
channel <- file("stdin", open = "r")
instance <- NULL
emit <- function(tag, data) {
  cat("\n", tag, jsonlite::toJSON(data, digits = NA, auto_unbox = TRUE), "\n", sep = "")
  flush(stdout())
}
predict_rows <- function(model, newdata) {
  # Keep the live bbotk instance even if the next generation is refused.
  for (frame in rev(sys.frames())) {
    if (exists("oi", frame, inherits = FALSE) &&
        inherits(frame$oi, "OptimInstanceBatchMultiCrit")) {
      instance <<- frame$oi
      break
    }
  }
  stage <- if (is.null(instance) || instance$archive$n_evals == 0L) "initialization" else "search"
  emit("@predict ", list(stage = stage, rows = as.data.frame(newdata)))
  answer <- readLines(channel, n = 1L, warn = FALSE)
  if (identical(answer, "STOP")) stop(errorCondition("budget", class = "budget_stop"))
  p <- jsonlite::fromJSON(answer)
  stopifnot(length(p) == nrow(newdata))
  data.frame(unfavorable = 1 - p, favorable = p)
}
predictor <- iml::Predictor$new(list(), data = train, y = factor(unlist(cfg$labels)),
                               predict.function = predict_rows, type = "prob", batch.size = 100000L)
options <- c(cfg$options, list(predictor = predictor, fixed_features = unlist(cfg$fixed),
                              lower = unlist(cfg$lower), upper = unlist(cfg$upper)))
moc <- do.call(MOCClassif$new, options)
interrupted <- tryCatch({
  moc$find_counterfactuals(x, desired_class = "favorable", desired_prob = c(cfg$threshold, 1))
  instance <- moc$optimizer
  FALSE
}, budget_stop = function(e) TRUE)
front <- list()
completed <- 0L
if (!is.null(instance) && instance$archive$n_evals > 0L) {
  completed <- instance$archive$n_evals
  if (interrupted) bbotk::assign_result_default(instance)
  result <- as.data.frame(instance$result)
  for (n in unlist(cfg$fixed)) result[[n]] <- x[[n]][1]
  objectives <- c("dist_target", "dist_x_interest", "no_changed", "dist_train")
  front <- result[, c(names(x), objectives), drop = FALSE]
}
emit("@done ", list(front = front, completed = completed, interrupted = interrupted))
close(channel)
