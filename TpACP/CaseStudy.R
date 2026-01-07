rm(list = ls())
# Chargement des librairies
library(FactoMineR)
suppressPackageStartupMessages(library(dplyr))
suppressPackageStartupMessages(library(tidyverse))
library(ggplot2)
suppressPackageStartupMessages(library(corrplot))
suppressPackageStartupMessages(library(VIM))
suppressPackageStartupMessages(library(factoextra))
# Importation du fichier
data <- readxl::read_excel("TP4_covC1234_DS19_20 .xlsx")
# Visualiser les données manquantes
# Utilisation de la fonction aggr() pour visualiser les valeurs manquantes
aggr(data, col=c('skyblue','black'), numbers=TRUE, sortVars=TRUE, 
     labels=names(data), cex.axis=.7, gap=3, ylab=c("Histogram of missing data","Pattern"))
#Imputation des 0 présents par la moyenne:
data <- data %>%
  mutate(across(where(is.numeric), ~ ifelse(. == 0, mean(., na.rm = TRUE), .)))
summary(data)
#Ajout des variables qualitatives avant et après la réalisation de la campagne:
data <- data %>%
  mutate(Avant_Apres = ifelse(grepl("BF", Campagne), "Avant", "Apres"))
#les statistiques descriptives par sous-ensemble
#Statistique pour les variables qualitatives discriminantes
# Histogramme de la variable SAISON
ggplot(data, aes(x = SAISON)) +
  geom_bar(fill = "skyblue", color = "black") +
  ggtitle("Histogramme de la variable SAISON") +
  xlab("Saison") +
  ylab("Fréquence") +
  theme_minimal()
# Histogramme de la variable Avant_Apres
ggplot(data, aes(x = Avant_Apres)) +
  geom_bar(fill = "lightcoral", color = "black") +
  ggtitle("Histogramme de la variable Avant_Apres") +
  xlab("Avant ou Après") +
  ylab("Fréquence") +
  theme_minimal()
# Statistiques descriptives par campagne
print("Statistiques par campagne :")
campagnes <- unique(data$Campagne)
for (camp in campagnes) {
  print(paste("Campagne :", camp))
  subset_campagne <- data %>% filter(Campagne == camp)
  print(summary(subset_campagne))
}

# Statistiques descriptives par saison (hiver / été)
print("Statistiques par saison :")
saisons <- unique(data$SAISON)
for (saison in saisons) {
  print(paste("Saison :", saison))
  subset_saison <- data %>% filter(SAISON == saison)
  print(summary(subset_saison))
}

# Statistiques descriptives avant et après ouverture du site (BF vs CA)
print("Statistiques avant et après ouverture du site :")
data_avant <- data %>% filter(grepl("BF", Campagne))
data_apres <- data %>% filter(grepl("CA", Campagne))

print("Avant ouverture (BF) :")
print(summary(data_avant))

print("Après ouverture (CA) :")
print(summary(data_apres))

# Affichage des histogrammes et boxplots pour chaque sous-ensemble de données
afficher_graphiques <- function(df, titre_prefix) {
  # Histogrammes pour chaque variable numérique
  for (var in colnames(df %>% select(where(is.numeric)))) {
    p <- ggplot(df, aes(.data[[var]])) +  # Utilisation de .data[[var]] pour éviter les conflits de noms
      geom_histogram(bins = 30, color = "black", fill = "skyblue") +
      ggtitle(paste(titre_prefix, " - Histogramme de", var)) +
      xlab(var) +
      ylab("Fréquence") +
      theme_minimal()
    print(p)  # Utiliser print() pour afficher le graphique
  }
  
  # Boxplots pour chaque variable numérique
  for (var in colnames(df %>% select(where(is.numeric)))) {
    p <- ggplot(df, aes(y = .data[[var]])) +  # Utilisation de .data[[var]] pour les boxplots aussi
      geom_boxplot(fill = "lightcoral") +
      ggtitle(paste(titre_prefix, " - Boxplot de", var)) +
      ylab(var) +
      theme_minimal()
    print(p)  # Utiliser print() pour afficher le graphique
  }
}
# Fonction pour afficher les matrices de corrélation
afficher_correlation <- function(df, titre) {
  cor_matrix <- cor(df %>% select(where(is.numeric)), use = "complete.obs")
  corrplot(cor_matrix, method = "color", type = "upper", tl.col = "black", tl.srt = 45,addCoef.col = "black",
           addCoefasPercent = TRUE , title = paste("Matrice de corrélation -", titre), mar = c(0, 0, 1, 0))
}

# Histogrammes, boxplots, et corrélations pour l'ensemble de l'échantillon
afficher_graphiques(data, "Ensemble de l'échantillon")
afficher_correlation(data, "Ensemble de l'échantillon")

# Analyse par campagne
campagnes <- unique(data$Campagne)
for (camp in campagnes) {
  subset_campagne <- data %>% filter(Campagne == camp)
  afficher_graphiques(subset_campagne, paste("Campagne", camp))
  afficher_correlation(subset_campagne, paste("Campagne", camp))
}

# Analyse par saison (hiver/été)
saisons <- unique(data$SAISON)
for (saison in saisons) {
  subset_saison <- data %>% filter(SAISON == saison)
  afficher_graphiques(subset_saison, paste("Saison", saison))
  afficher_correlation(subset_saison, paste("Saison", saison))
}

# Analyse avant et après ouverture du site (BF vs CA)
data_avant <- data %>% filter(grepl("BF", Campagne))
data_apres <- data %>% filter(grepl("CA", Campagne))
# Avant
afficher_graphiques(data_avant, "Avant ouverture (BF)")
afficher_correlation(data_avant, "Avant ouverture (BF)")
# Après
afficher_graphiques(data_apres, "Après ouverture (CA)")
afficher_correlation(data_apres, "Après ouverture (CA)")

# Analyse en Composantes Principales (ACP)
# Sélection des variables numériques pour l’ACP et suppression des colonnes de texte
data_numeric <- data %>%
  select(where(is.numeric)) %>%
  scale(center = TRUE, scale = TRUE) # centrage et réduction
# Réalisation de l'ACP
res_pca <- PCA(data_numeric, graph = FALSE)
print(res_pca)
# Choix du nombre d'axe factoriel:
#Extraction des valeurs propres:
inertie_expliquee <- res_pca$eig
print("Inertie expliquée par composante :")
print(inertie_expliquee)
# Barplot pour afficher le pourcentage de la variance expliquée par chaque composante
barplot(inertie_expliquee[, 2], names.arg = 1:nrow(inertie_expliquee), 
        main = "Pourcentage de la variance expliquée par chaque composante",
        xlab = "Composantes principales",
        ylab = "Pourcentage de variance expliquée",
        col = "skyblue")
# Ajout de lignes connectées pour montrer la progression cumulée
lines(x = 1:nrow(inertie_expliquee), inertie_expliquee[, 2], 
      type = "b", pch = 19, col = "red")
# Calcul de la somme d'inertie expliquée pour évaluer la qualité de la réduction de dimension
inertie_cumulee <- cumsum(inertie_expliquee[, 2])
print("Inertie cumulée :")
print(inertie_cumulee)
barplot(inertie_cumulee, col = "skyblue", main = "Inertie cumulée par composante", ylab = "Inertie (%)", xlab = "Composantes")
# Afficher le graphique des valeurs propres
fviz_eig(res_pca, addlabels = TRUE)
# Créer le graphique du cercle de corrélation pour la qualité de représentation des individus
fviz_pca_var(res_pca, 
             col.var = "cos2", # Utiliser la qualité de représentation (cos2) pour la couleur
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"), # Palette de couleurs
             repel = TRUE, 
             title = "Cercle de Corrélation des Variables (qualité de représentation des individus)")
# Créer le graphique du cercle de corrélation pour la contribution des individus
fviz_pca_var(res_pca, 
             col.var = "contrib", # Utiliser la qualité de représentation (cos2) pour la couleur
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"), # Palette de couleurs
             repel = TRUE, 
             title = "Cercle de Corrélation des Variables (contribution des individus)")
#Analyse des variables:
# Contributions des variable au premier axe factoriel
fviz_contrib(res_pca, choice = "var", axes = 1, top = 10)
# Contributions of variables au deuxième axe factoriel
fviz_contrib(res_pca, choice = "var", axes = 2, top = 10)
# Cosinus carré des variables sur la première composante principale (PC1)
fviz_cos2(res_pca, choice = "var", axes = 1, top = 10) +
  ggtitle("Qualité de la représentation des variables sur la PC1 (cos²)")

# Cosinus carré des variables sur la deuxième composante principale (PC2)
fviz_cos2(res_pca, choice = "var", axes = 2, top = 10) +
  ggtitle("Qualité de la représentation des variables sur la PC2 (cos²)")
# Analyse des individus:
# Coordonnées des individus
res_pca$ind$coord
# Cos 2 des individus
res_pca$ind$cos2
#Contribution des individus
res_pca$ind$contrib
#Nuage de points dans le nouvel espace en fct de leur qualité de représentation:
fviz_pca_ind(res_pca,  col.ind="cos2") +
  scale_color_gradient2(low="blue", mid="white", 
                        high="red", midpoint=0.50)+
  theme_minimal()
# Créer un graphique combiné des individus et des variables
fviz_pca_biplot(res_pca,
                select.ind = list(cos2 = 0.5), # Sélectionner les individus avec cos² > 50%
                select.var = list(cos2 = 0.5), # Sélectionner les variables avec cos² > 50%
                repel = TRUE, # Éviter le chevauchement des étiquettes
                title = "Biplot des Individus et des Variables (cos² > 50%)",
                col.ind = "blue", # Couleur des individus
                col.var = "red" # Couleur des variables
)
# Discrimination suivant la var qualitative saison:
resultat_acp_saison <- PCA(data %>% select(where(is.numeric), SAISON), 
                           quali.sup = 16,  # Colonne de la variable qualitative SAISON
                           graph = TRUE)
fviz_pca_ind(resultat_acp_saison, habillage = 16,
             addEllipses =TRUE, ellipse.level = 0.68) +
  scale_color_brewer(palette="Dark2") +
  theme_minimal()
resultat_acp_saison$quali.sup
res.desc <- dimdesc(resultat_acp_saison, axes = c(1,2), proba = 0.05)
# Description de la dim 1 et 2
res.desc
# Exécution de l'ACP avec Avant_Apres comme variable qualitative supplémentaire
resultat_acp_avant_apres <- PCA(data %>% select(where(is.numeric), Avant_Apres), 
                                quali.sup = 16,  # Colonne de la variable qualitative Avant_Apres
                                graph = TRUE)
# Visualisation de la discrimination des individus suivant Avant_Apres
fviz_pca_ind(resultat_acp_avant_apres, habillage = 16,
             addEllipses = TRUE, ellipse.level = 0.68) +
  scale_color_brewer(palette = "Dark2") +
  theme_minimal()

# Afficher les contributions de la variable qualitative Avant_Apres
resultat_acp_avant_apres$quali.sup

# Analyse de la description des dimensions 1 et 2 en fonction de Avant_Apres
res.desc_avant_apres <- dimdesc(resultat_acp_avant_apres, axes = c(1, 2), proba = 0.05)
# Description de la dimension 1 et 2
res.desc_avant_apres