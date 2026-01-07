# Installation des librairies nécessaires
install.packages("ade4")
install.packages("rgl")
install.packages("ggplot2")
install.packages("dplyr")

# Charger les bibliothèques
library(ade4)
library(rgl)
library(ggplot2)
library(dplyr)

# Charger les données EN CHANGEANT LE CHEMIN

data.txt <- read.table("data_PDE20.txt", header = TRUE)

# Boucle pour remplacer les virgules par des points, puis convertir en numérique
for (col in names(data.txt)) {
  if (is.character(data.txt[[col]])) {
    # Remplacer les virgules par des points
    data.txt[[col]] <- gsub(",", ".", data.txt[[col]])
    # Convertir en numérique
    data.txt[[col]] <- as.numeric(data.txt[[col]])
  }
}

# Partie 1 : L'ACP sur l'espace de variables Rp

# 1. Visualisation de la matrice et calcul des indicateurs statistiques
# Visualisation de la matrice X
n <- nrow(data.txt)
p <- ncol(data.txt)
print("Matrice X (n, p) :")
print(data.txt)

# Calcul des indicateurs statistiques classiques
variances <- apply(data.txt, 2, var)
ecarts_type <- apply(data.txt, 2, sd)
covariance_matrix <- cov(data.txt)

# Affichage des résultats
print("Variances de chaque variable :")
print(variances)
print("Écarts-types de chaque variable :")
print(ecarts_type)
print("Matrice de covariance :")
print(covariance_matrix)

# 2. Mise en œuvre de l'ACP
# Centrage des données
data_centered <- scale(data.txt, center = TRUE, scale = FALSE)

# Calcul des valeurs propres et vecteurs propres de la matrice de covariance
eigen_results <- eigen(covariance_matrix)
valeurs_propres <- eigen_results$values  # Lambda
vecteurs_propres <- eigen_results$vectors  # U

# Affichage des valeurs propres et vecteurs propres
print("Valeurs propres :")
print(valeurs_propres)
print("Vecteurs propres (axes factoriels) :")
print(vecteurs_propres)

# Projection des individus dans le nouvel espace des composantes principales
projection <- as.matrix(data_centered) %*% vecteurs_propres
colnames(projection) <- paste("Composante", 1:p)

# Visualisation du nuage de points dans le plan des premières composantes principales
plot(projection[,1], projection[,2], main="Nuage des individus dans le plan factoriel 1-2",
     xlab="Première composante principale", ylab="Deuxième composante principale", col="blue", pch=19)
abline(h=0, v=0, col="red", lty=2)

# Si les données sont en 3 dimensions ou plus, utiliser plot3d pour visualiser en 3D
if (p >= 3) {
  plot3d(projection[,1], projection[,2], projection[,3], col = "blue", size = 5,
         xlab="Composante 1", ylab="Composante 2", zlab="Composante 3")
}


# Partie 2 : Qualité de l'ACP

# 3. Représentation de l'inertie expliquée cumulée
# Standardisation des données
n <- nrow(data.txt)
p <- ncol(data.txt)
data.matrix <- scale(data.txt)

# Matrice de covariance et valeurs propres
data.trs.cov <- cov(data.matrix)
eigen_results <- eigen(data.trs.cov)
Lambda <- eigen_results$values
MatriceU <- eigen_results$vectors

inertieCum <- cumsum(Lambda) / sum(Lambda)
barplot(inertieCum, main="Inertie cumulée", xlab="Composantes principales",
        ylab="Somme cumulée d'inertie", col="blue")

# 4. Calcul des nouvelles coordonnées des individus sur les composantes principales et qualité de projection
k <- 3
NouvelleMatriceU <- MatriceU[, 1:k]
ComposantesPrincipalesR <- data.matrix %*% NouvelleMatriceU
ComposantesPrincipales <- data.matrix %*% MatriceU

sumCk <- rowSums(ComposantesPrincipalesR^2)
sumCp <- rowSums(ComposantesPrincipales^2)
Q <- sumCk / sumCp

print("Nouvelles coordonnées des individus sur les premières composantes principales :")
print(ComposantesPrincipalesR)

print("Qualité de la projection des individus (Q) :")
print(Q)

# 5. Contribution de chaque individu à l'inertie de chaque axe factoriel
numGamma <- (ComposantesPrincipalesR^2) / n
denGamma <- diag(1 / Lambda[1:k], k, k)
gammaij <- numGamma %*% denGamma
print("Contribution des individus à chaque axe factoriel :")
print(gammaij)

list(ComposantesPrincipalesR, Lambda, gammaij)


# 6. Vérification du plan factoriel
ACP_lib <- dudi.pca(data.txt, center = TRUE, scale = TRUE, nf = 2, scannf = FALSE)
premier_plan_ade4 <- ACP_lib$li  # Coordonnées des individus sur les deux premières composantes principales

ACP_manuel <- data_centered %*% vecteurs_propres[, 1:2]


#Comparaison des résultats
print("Valeurs propres avec dudi.pca :")
print(ACP_lib$eig)
print("Valeurs propres calculées manuellement:")
print(valeurs_propres)

print("Premier plan factoriel - Calcul manuel :")
print(ACP_manuel)
print("Premier plan factoriel - dudi.pca() :")
print(premier_plan_ade4)

# Comparaison visuelle
plot(ACP_manuel, main = "Premier plan factoriel - Calcul manuel", xlab = "Composante 1", ylab = "Composante 2", col = "blue", pch = 19)
points(premier_plan_ade4, col = "red", pch = 4)
legend("topright", legend = c("Calcul manuel", "dudi.pca()"), col = c("blue", "red"), pch = c(19, 4))

# 7. Représentation graphique des individus dans le nouveau sous-espace
CP1 <- ACP_manuel[, 1]  # Première composante principale (calcul manuel)
CP2 <- ACP_manuel[, 2]  # Deuxième composante principale (calcul manuel)

plot(CP1, CP2, main = "Projection des individus dans le nouveau sous-espace",
     xlab = "Première composante principale (CP1)", ylab = "Deuxième composante principale (CP2)", col = "blue", pch = 19)
text(CP1, CP2, labels = rownames(data.txt), pos = 1, col = "red")
legend("topright", legend = c("Individus"), col = "red", pch = 1)

# Partie 3 : Etude de la forme du nuage initiale et réduction de dimension2

# 8. Nuage ìsotrope

# Question 8.1
# Génération de 3 vecteurs gaussiens indépendants
n <- 1000  # Taille de l'échantillon
X <- rnorm(n, mean = 0, sd = 1)
Y <- rnorm(n, mean = 0, sd = 1)
Z <- rnorm(n, mean = 0, sd = 1)

# Création de la matrice des points et normalisation
V <- cbind(X, Y, Z)
V_normalized <- V / sqrt(rowSums(V^2))

# Visualisation du nuage
open3d()
plot3d(V_normalized[,1], V_normalized[,2], V_normalized[,3], col = rainbow(n), main="Nuage isotrope")

# ACP sur le nuage isotrope
V_acp <- prcomp(V_normalized, center = TRUE, scale. = FALSE)
summary(V_acp)

# Question 8.2
sample_sizes <- c(50, 200, 500, 1000)
results <- list()

for (n in sample_sizes) {
  X <- rnorm(n, mean = 0, sd = 1)
  Y <- rnorm(n, mean = 0, sd = 1)
  Z <- rnorm(n, mean = 0, sd = 1)
  
  V <- cbind(X, Y, Z)
  V_normalized <- V / sqrt(rowSums(V^2))
  
  V_acp <- prcomp(V_normalized, center = TRUE, scale. = FALSE)
  
  results[[as.character(n)]] <- list(
    covariance_matrix = cov(V_normalized),
    eigenvalues = V_acp$sdev^2,
    quality_projection = sum((V_acp$sdev^2)[1:2]) / sum(V_acp$sdev^2)
  )
}

print(results)


# 9. Nuage non isotrope

# Générer les données
set.seed(123)
x <- sort(rnorm(990))
y <- rnorm(990)
z <- rnorm(990) + atan2(x, y)
data <- data.frame(x, y, z)

# Tailles d'échantillons
sample_sizes <- seq(100, 990, 100)

# Initialisation des résultats
cov_matrices <- list()
eig_values <- matrix(NA, nrow = length(sample_sizes), ncol = 3)
quality_projection <- numeric(length(sample_sizes))

# Fonction pour la qualité de projection
calculate_quality_projection <- function(data_centered, vecteurs_propres, k) {
  CompR <- data_centered %*% vecteurs_propres[, 1:k]
  CompTotal <- data_centered %*% vecteurs_propres
  mean(rowSums(CompR^2) / rowSums(CompTotal^2))
}

# Boucle sur les tailles d'échantillons
for (i in seq_along(sample_sizes)) {
  n <- sample_sizes[i]
  data_sample <- data[1:n, ]
  data_centered <- scale(data_sample, center = TRUE, scale = TRUE)
  
  cov_matrix <- cov(data_centered)
  cov_matrices[[i]] <- cov_matrix
  eigen_results <- eigen(cov_matrix)
  eig_values[i, ] <- eigen_results$values
  quality_projection[i] <- calculate_quality_projection(data_centered, eigen_results$vectors, k = 2)
}

# Qualité de projection
quality_df <- data.frame(Sample_Size = sample_sizes, Quality = quality_projection)
ggplot(quality_df, aes(x = Sample_Size, y = Quality)) +
  geom_line(color = "blue") + geom_point(color = "red") + labs(title = "Qualité de projection", x = "Taille d'échantillon", y = "Qualité de projection") + theme_minimal()

# Que vous donne une telle ACP ? Devez-vous normées les données ?
cat("L'ACP sur ces données montre une qualité de projection fluctuante avec la taille de l'échantillon, stabilisant autour de 0.84 pour les plus grands échantillons. Ces variations reflètent des différences dans la structure de corrélation selon la taille des sous-échantillons.
Par ailleurs,  La normalisation est nécessaire ici, car les variables x, y et z n'ont pas les mêmes échelles et z subit une transformation non linéaire. La normalisation assure une contribution équitable de chaque variable à l'ACP.
")

# 10. Points extrémaux

# Générer des points extrêmes
x_extreme <- c(x, rep(5, 10))
y_extreme <- c(y, rep(-3, 10))
z_extreme <- c(z, rnorm(10))

# ACP centrée et normée sur les données originales et avec points extrêmes
data_original <- data.frame(x, y, z)
data_extreme <- data.frame(x_extreme, y_extreme, z_extreme)

acp_centree <- dudi.pca(data_original, center = TRUE, scale = FALSE, scannf = FALSE, nf = 3)
acp_centree_extreme <- dudi.pca(data_extreme, center = TRUE, scale = FALSE, scannf = FALSE, nf = 3)
acp_normee <- dudi.pca(data_original, center = TRUE, scale = TRUE, scannf = FALSE, nf = 3)
acp_normee_extreme <- dudi.pca(data_extreme, center = TRUE, scale = TRUE, scannf = FALSE, nf = 3)

# Affichage des résultats
print("ACP centrée sur les données originales :")
summary(acp_centree)
print("ACP centrée sur les données avec points extrêmes ajoutés :")
summary(acp_centree_extreme)
print("ACP normée sur les données originales :")
summary(acp_normee)
print("ACP normée sur les données avec points extrêmes ajoutés :")
summary(acp_normee_extreme)

#qu’observez-vous ? Que pouvez-vous conclure sur le fait de centrer ou de normer les données.
cat("L'ACP centrée sans normalisation montre que la première composante principale capte la majorité de l'inertie (75.32%), mais l'ajout de points extrêmes réduit cette proportion à 71.85%, répartissant davantage l'inertie sur les autres axes. En revanche, l'ACP normée répartit dès le départ l'inertie de manière plus équilibrée (53.27% pour la première composante), et l'effet des points extrêmes est plus marqué, avec une répartition encore plus homogène (51.30% pour Ax1). En conclusion, la normalisation est utile pour équilibrer l'influence des variables de différentes échelles, mais elle rend l'analyse plus sensible aux outliers, qui affectent davantage la structure de l'inertie.")
