# Load required packages
library(ggplot2)
library(car)
library(FSA)

# Ensure Provider is a factor
data$Provider <- as.factor(data$Provider)

#Initial
print("=============== ONE-WAY ANOVA (Speed ~ Provider) ===============")
print("Providers and sample counts:")
print(table(data$Provider))

# Boxplot
print("Generating boxplot: Speed by Provider")
ggplot(data, aes(x = Provider, y = Speed, fill = Provider)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Speed Distribution by Provider",
       x = "Provider", y = "Speed (tokens/sec)")

#ANOVA one-way
anova_model <- aov(Speed ~ Provider, data = data)

print("Shapiro-Wilk Normality Test on ANOVA Residuals")
print(shapiro.test(residuals(anova_model)))

print("Levene Test (Homogeneity of Variances)")
print(leveneTest(Speed ~ Provider, data = data))

print("ANOVA Results:")
print(summary(anova_model))

# ANOVA significance check
if (summary(anova_model)[[1]][["Pr(>F)"]][1] < 0.05) {
  print("ANOVA significant → Running Tukey post-hoc...")
  print(TukeyHSD(anova_model))
} else {
  print("ANOVA NOT significant → No post-hoc test required.")
}

print("=============== ANOVA COMPLETE ===============")

###############################################################
# 3. Non-Parametric Analysis: Kruskal–Wallis Test
###############################################################

print("=============== KRUSKAL–WALLIS TEST (Speed ~ Provider) ===============")

kw <- kruskal.test(Speed ~ Provider, data = data)
print(kw)

# If KW significant → Dunn test
if (kw$p.value < 0.05) {
  print("Kruskal–Wallis significant → Running Dunn Post-hoc Test...")
  print(dunnTest(Speed ~ Provider, data = data, method = "bonferroni"))
} else {
  print("Kruskal–Wallis NOT significant → No post-hoc test required.")
}

print("=============== KRUSKAL–WALLIS COMPLETE ===============")

###############################################################
# End of script
###############################################################
