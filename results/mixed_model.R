library(arrow)
library(dplyr)
library(lme4)
library(lmerTest)


# ==========================================================
# LOAD DATA
# ==========================================================

overlap <- 10

df_local <- read_parquet(
  paste0("results_model_local_overlap_", overlap, ".parquet")
)

df_global <- read_parquet(
  paste0("results_model_global_overlap_", overlap, ".parquet")
)


# ==========================================================
# IDS
# ==========================================================

extract_ids <- function(df){

  df %>%
    mutate(

      main_volume = sub(
        "_subvol_[0-9]+$",
        "",
        volume_id
      ),

      patient = toupper(
        sub(
          "_.*",
          "",
          main_volume
        )
      )
    )
}


df_local  <- extract_ids(df_local)
df_global <- extract_ids(df_global)



# ==========================================================
# METRICS
# ==========================================================

metrics <- c(
  "psnr_h","psnr_e","psnr_mean",
  "ssim_h","ssim_e","ssim_mean",
  "hfen_h","hfen_e","hfen_mean"
)



# ==========================================================
# KEEP ONLY REQUIRED COLUMNS
# ==========================================================

keep_cols <- c(
  "volume_id",
  "main_volume",
  "patient",
  metrics
)


df_local  <- df_local[, keep_cols]
df_global <- df_global[, keep_cols]



# ==========================================================
# MERGE PAIRED SUBVOLUMES
# ==========================================================

df <- merge(
  df_global,
  df_local,
  by=c(
    "volume_id",
    "main_volume",
    "patient"
  ),
  suffixes=c("_global","_local")
)


cat("Matched subvolumes :", nrow(df), "\n")
cat("Patients           :", length(unique(df$patient)), "\n")
cat("Main volumes       :", length(unique(df$main_volume)), "\n\n")



# ==========================================================
# CREATE UNIQUE MAIN VOLUME ID
# ==========================================================

df <- df %>%
  mutate(
    main_volume_random =
      interaction(
        patient,
        main_volume,
        drop = TRUE
      )
  )



# ==========================================================
# BUILD DIFFERENCES
# ==========================================================

for(metric in metrics){

  df[[paste0(metric, "_diff")]] <-
    df[[paste0(metric, "_global")]] -
    df[[paste0(metric, "_local")]]
}



# ==========================================================
# MIXED MODELS
# ==========================================================

cat(
sprintf(
"%-12s %12s %12s %12s %12s %12s %12s %12s\n",
"Metric",
"Estimate",
"SE",
"df",
"t",
"p",
"CI low",
"CI high"
)
)

cat(rep("-",115),"\n",sep="")



results <- list()


for(metric in metrics){

  diff_metric <- paste0(metric, "_diff")


  formula <- as.formula(
    paste0(
      diff_metric,
      " ~ 1 + (1|patient) + (1|main_volume_random)"
    )
  )


  fit <- lmer(
    formula,
    data=df,
    REML=FALSE
  )


  s <- summary(fit)


  # Intercept = mean(Global - Local)
  est <- coef(s)[1,"Estimate"]
  se  <- coef(s)[1,"Std. Error"]
  df_ <- coef(s)[1,"df"]
  t   <- coef(s)[1,"t value"]
  p   <- coef(s)[1,"Pr(>|t|)"]


  ci <- confint(
    fit,
    parm="(Intercept)",
    method="Wald"
  )


  results[[metric]] <- list(
    model = fit,
    estimate = est,
    pvalue = p,
    CI = ci
  )


  cat(
    sprintf(
      "%-12s %12.5f %12.5f %12.1f %12.3f %12.3e %12.5f %12.5f\n",
      metric,
      est,
      se,
      df_,
      t,
      p,
      ci[1],
      ci[2]
    )
  )

}



# ==========================================================
# CHECK LAST MODEL
# ==========================================================

cat("\nVariance components (last model):\n")

print(
  VarCorr(fit)
)


cat("\nSingular fit:\n")

print(
  isSingular(fit)
)



# ==========================================================
# RESIDUAL CHECK
# ==========================================================

res <- residuals(fit)


hist(
  res,
  breaks=15,
  main="Residuals",
  xlab="Residual"
)


qqnorm(res)
qqline(res)


shapiro.test(res)



# ==========================================================
# SUMMARY PER MAIN VOLUME
# ==========================================================

df %>%
group_by(main_volume) %>%
summarise(
    mean_diff =
      mean(psnr_mean_global - psnr_mean_local),

    sd_diff =
      sd(psnr_mean_global - psnr_mean_local)
)
