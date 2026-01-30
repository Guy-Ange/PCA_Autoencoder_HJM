"""
Projet ACT109 - Modélisation des Taux d'Intérêt (Vasicek & HJM)
Auteur : Guy Ange GROGUHE

Ce script analyse une base de données de structure par terme des taux d'intérêt.
Il implémente :
1. Une lecture de données réelles de taux sur plusieurs maturités.
2. Une calibration du modèle de Vasicek pour les taux courts.
3. Une analyse en Composantes Principales (ACP) pour le modèle HJM.
4. Un test de stabilité temporelle des facteurs du modèle.
5. Une analyse de la structure de donnée avec un auto-encodeur en comparaison avec PCA pour le modèle HJM.

J'utilise des modeles canonique de la finance quantitative ce qui peut causer une similarité structurelle
mais l'ensemble du raisonnement et du code est le mien
"""


# =============================================================================
# 0. MES PACKAGES POUR LE PROJET
# =============================================================================
import os
import glob
import pandas as pd
import numpy as np
import scipy.optimize as opt
from sklearn.decomposition import PCA 
import matplotlib.pyplot as plt

import tensorflow as tf
from keras.models import Model
from keras.layers import Input, Dense
from keras.optimizers import Adam


# =============================================================================
# 1. FONCTION UTILITAIRES
# =============================================================================

def calculer_variations(df):
    """
    Calcule les variations absolues des taux : r(t+1) - r(t).
    Nécessaire pour l'approche HJM (modélisation des chocs).
    """
    return df.diff().dropna() # faire la difference (ligne[i] - ligne[i-1]) et supprime NAN(1re ligne)



# =============================================================================
# 2. FONCTION TELECHARGEMENT ET VISUALISATION DES DONNEES
# =============================================================================
class TelechargerCourbeTaux:
    """ Cette classe permet de telecharger toutes les données de chaque maturité et les concatène dans une 
     dataframe unique  """
    def __init__(self, dossier_source="data"):
        self.dossier = dossier_source
        self.echeances = ["1M", "3M", "6M", "1Y", "2Y", "5Y", "10Y", "30Y"]

    def generer_donnees(self, date_debut="2021-01-01"):
       
        # On cherche les fichiers csv dans le dossier data
        fichiers_trouves = glob.glob(os.path.join(self.dossier, "*.csv"))
        
        collecte_series = []

        for chemin in fichiers_trouves:
            
            identifiant = os.path.basename(chemin).split('.')[0] # On recupere que le nom du fichier sans l'extension
            
            # On lit localement le fichier 
            df_unitaire = pd.read_csv(chemin, index_col=0, parse_dates=True, na_values='.')
            
            # On choisit le bon nom pour la colonne
            df_unitaire.columns = [identifiant]
            collecte_series.append(df_unitaire)

        # On fusionne toutes les données de chaque maturités
        nappe_brute = pd.concat(collecte_series, axis=1)

        # --- RÉORGANISATION ET NETTOYAGE ---
        
        # 1. On met les echéances par ordre croissant 
        cols_finales = [t for t in self.echeances if t in nappe_brute.columns]

        nappe_ordonnee = nappe_brute[cols_finales] # en pourcentage

        # 2. Mise à l'échelle et nettoyage des lignes vides 

        nappe_decimal = nappe_ordonnee/100  # en decimal
        nappe_trie = nappe_decimal.sort_index()
        nappe_interpoler = nappe_trie.interpolate(method='linear', limit_direction='both')
        nappe_propre = nappe_interpoler.dropna(how='all')

        # 3. On choisit le debut de la periode à analyser
        return nappe_propre.loc[date_debut:].sort_index()

    def visualiser_courbe(self, df):
        """ On visualise l'evolution graphique des taux US"""
        df.plot(figsize=(12, 6), title="Courbe des taux US par maturités (Post-COVID)")
        plt.xlabel("Date d'observation")
        plt.ylabel("Taux d'intérêt(Décimal)")
        plt.grid(True, alpha=0.3)
        plt.show()

# =============================================================================
# 2. FONCTION UTILITAIRES
# =============================================================================

def calculer_variations(df):
    """
    Calcule les variations absolues des taux : r(t+1) - r(t).
    Nécessaire pour l'approche HJM (modélisation des chocs).
    """
    return df.diff().dropna() # faire la difference (ligne[i] - ligne[i-1]) et supprime NAN(1re ligne)


# =============================================================================
# 3. Calibration par Régression du modele VASICEK
# =============================================================================

class EstimateurVasicek():
    """ On estime les parametres à partir des données."""

    def __init__(self, data_series, dt=1/252):
        self.r = data_series.values # taux US de maturité 1M
        self.dt = dt                   # pas de temps
        self.params = {}

    def _log_likelihood(self, params):
        # Les parametres qu'on doit estimer  : kappa (vitesse), theta (cible), sigma (volatilité)
        kappa, theta, sigma = params
        if sigma <= 0 or kappa <= 0: return 1e10
        
        n = len(self.r)
        # Formules de transition pour la vraisemblance exacte
        exp_k = np.exp(-kappa * self.dt)
        mu = self.r[:-1] * exp_k + theta * (1 - exp_k)
        variance = (sigma**2 / (2 * kappa)) * (1 - exp_k**2)
        
        # Calcul de la log-vraisemblance négative qui doit être optimiser
        log_lik = -0.5 * (n - 1) * np.log(2 * np.pi * variance) - \
                  np.sum((self.r[1:] - mu)**2) / (2 * variance)
        return -log_lik

    def compute(self):
        # On initialise l'optimiseur
        guess = [0.5, self.r.mean(), 0.05]
        res = opt.minimize(self._log_likelihood, guess, method='Nelder-Mead')
        
        k, th, sig = res.x
        self.params = {"kappa": k, "cible": th, "volatilite": sig}
        return self.params  



# =============================================================================
# 4. EXTRACTION DE FACTEURS DE LA COURBE DE TAUX PAR PCA
# =============================================================================

def extraction_facteurs_pca(data_diff, n_components=3):
   
    extraction_facteurs = PCA(n_components=n_components)
    extraction_facteurs.fit(data_diff)
    return extraction_facteurs

def test_stabilite_temporelle(df):
   
    # Coupure à 80% de l'historique pour simuler "l'année précédente" vs "maintenant"
    n = len(df)
    cut_idx = int(n * 0.8)
    
    df_train = df.iloc[:cut_idx]
    df_full = df
    
    # Calcul des variations
    diff_train = calculer_variations(df_train)
    diff_full = calculer_variations(df_full)
    
    if len(diff_train) < 10: # Sécurité si trop peu de données
        return 0.0

    # Calibration sur les deux périodes
    pca_train = extraction_facteurs_pca(diff_train)
    pca_full = extraction_facteurs_pca(diff_full)
    
    # Comparaison du 1er vecteur propre 

    # On utilise le produit scalaire (dot product) des vecteurs unitaires
    v1 = pca_train.components_[0]
    v2 = pca_full.components_[0]
    
    # On a stabilité lorsque le score est proche de 1
    score = np.abs(np.dot(v1, v2))
    
    return score


# =============================================================================
# 5. EXTRACTION DE FACTEURS NON LINEAIRE PAR AUTOENCODER
# =============================================================================

def extraction_facteurs_autoencoder(data_levels, n_components=3, epochs=100, batch_size=32, test_size=0.2):

    # 0. Je travaille volontairement sur les variations car HJM s'interesse à elle
    data_diff = calculer_variations(data_levels)

    
    # 1. Split Chronologique
    n = len(data_diff)
    train_size = int(n * (1 - test_size))
    
    X_train = data_diff.iloc[:train_size]
    X_test = data_diff.iloc[train_size:]
    
    # 2. PRÉPARATION et NORMALISATION (Base sur X_train)

    input_dim = data_diff.shape[1] # nombre d'entrée 
    
    mean_data = X_train.mean()
    std_data = X_train.std()
    
    X_train_scaled = (X_train - mean_data) / std_data
    X_test_scaled = (X_test - mean_data) / std_data 
    
    # Calcul de la variance totale des données de TEST pour l'évaluation
     
    total_variance_test = np.sum(np.var(X_test_scaled.values, axis=0))# somme de variance par maturité
    
    # 3. DÉFINITION DE L'ARCHITECTURE
    input_layer = Input(shape=(input_dim,), name='input_layer')
    encoded = Dense(6, activation='tanh', name='hidden_encoder')(input_layer) 
    factor_layer = Dense(n_components, activation='linear', name='latent_factors')(encoded)
    decoded = Dense(6, activation='tanh', name='hidden_decoder')(factor_layer)
    output_layer = Dense(input_dim, activation='linear', name='output_layer')(decoded)
    
    autoencoder = Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    
    print(f"\n[Autoencoder] Entraînement sur {len(X_train)} observations. Test sur {len(X_test)} observations.")
    
    # 4. ENTRAÎNEMENT
    autoencoder.fit(
        X_train_scaled, 
        X_train_scaled, 
        epochs=epochs, 
        batch_size=batch_size,
        shuffle=False,  # pour la stabilité temporelle
        verbose=0 
    )
    
    # 5. ÉVALUATION sur l'ensemble de TEST
    test_mse = autoencoder.evaluate(X_test_scaled, X_test_scaled, verbose=0)
    final_rmse_test = np.sqrt(test_mse)
    variance_capture_test = 1.0 - (test_mse / total_variance_test)
    
    # 6. EXTRACTION DES FACTEURS (sur l'ensemble COMPLET pour la visualisation)
    
    encoder = Model(inputs=input_layer, outputs=factor_layer)

    # Standardiser les données pour le reseau et calcule des facteurs
    data_diff_scaled = (data_diff - mean_data) / std_data
    factors = encoder.predict(data_diff_scaled)

    # --- AJOUTER LA NORMALISATION DES FACTEURS ---
    # Calculer la moyenne et l'écart-type des facteurs 
    mean_factors = factors.mean(axis=0)
    std_factors = factors.std(axis=0)

    # Standardiser les facteurs
    factors_normalized = (factors - mean_factors) / std_factors
    # ---------------------------------------------
    
    return final_rmse_test, variance_capture_test, factors_normalized, data_diff_scaled



# =============================================================================
# 6. FONCTION PRINCIPALE: ANALYSER
# =============================================================================

def analyser():
    """
    Fonction principale requise.
    Analyse une base de données de taux d'intérêt (Yield Curve).
    
    Paramètre : df (pd.DataFrame)
                Index : Dates
                Colonnes : Maturités (ex: '1Y', '2Y', '10Y'...)
    .
    """
    print("--- C'est parti pour l'analyse! ---")
    
    # 1. ----------Preparation des donnees--------------------------------------------

    donnees  = TelechargerCourbeTaux(dossier_source='data')
    df_clean = donnees.generer_donnees()
    data_diff = calculer_variations(df_clean)

    # 2.------Modèle Vasicek (sur la colonne de taux la plus courte)-----------------------

    col_court = df_clean.columns[0] # On calibre pour la courbe de maturité 1M
    try:
        estimator = EstimateurVasicek(df_clean['1M']) # On instancie l'optimiseur

        estimator.compute() # calcul des parametres

        params = estimator.params # extraction des parametres

        print(f"\n[Vasicek] Calibration sur le taux court ({col_court}) :")
        print(f"  - Vitesse retour moyenne (k) : {params['kappa']:.4f}")
        print(f"  - Cible long terme (theta)   : {params['cible']:.2%}")
        print(f"  - Volatilité (sigma)         : {params['volatilite']:.2%}")
    except Exception as e:
        print(f"\n[Vasicek] Erreur de calibration : {e}")
    
    # 3.----------Analyse HJM (PCA)----------------------------------------------------

    print(f"Données chargées : {df_clean.shape[0]} dates, {df_clean.shape[1]} maturités.")
    pca = extraction_facteurs_pca(data_diff)
    
    var_exp = pca.explained_variance_ratio_
    total_var = np.sum(var_exp) * 100
    
    print("\n[HJM] Analyse en Composantes Principales (Facteurs de la Nappe) :")

    print(f"  - Facteur 1 (Niveau)   : {var_exp[0]:.2%} de variance")
    print(f"  - Facteur 2 (Pente)    : {var_exp[1]:.2%} de variance")
    print(f"  - Facteur 3 (Courbure) : {var_exp[2]:.2%} de variance")
    print(f"  > Total expliqué       : {total_var:.2f}%")

    ## 3.1.VISUALISATION DES RÉSULTATS:Projection des variations des taux sur les deux premiers facteurs

    components = pca.transform(data_diff)
    pca_df = pd.DataFrame(data=components[:, 0:2],
                          columns=['Composante 1', 'Composante 2'])

    plt.figure(figsize=(10, 6))
    plt.scatter(pca_df['Composante 1'], pca_df['Composante 2'], alpha=0.5, color='blue')
    plt.title("Projection des données sur les deux premières composantes principales")
    plt.xlabel(f"Composante 1 (Niveau) - Variance: {var_exp[0]:.2%}")
    plt.ylabel(f"Composante 2 (Pente) - Variance: {var_exp[1]:.2%}")
    plt.grid(True)
    plt.show() 
    
    
    ## 3.2.ANALYSE DE LA VARIANCE EXPLIQUÉE:Affiche la proportion de variance expliquée par chaque composante

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(pca.explained_variance_ratio_)+1),
             np.cumsum(pca.explained_variance_ratio_), marker='o')
    plt.title("Variance expliquée cumulée par l'ACP")
    plt.xlabel("Nombre de composantes principales")
    plt.ylabel("Variance expliquée cumulée")
    plt.grid(True)
    plt.show()

    
    ## 3.3.Test de Stabilité (Objectif : voir si l'ajout de données change le modèle)

    stabilite = test_stabilite_temporelle(df_clean)
    print(f"\n[Stabilité] Score de robustesse temporelle (0-1) : {stabilite:.4f}")
    if stabilite > 0.95:
        print("  > Conclusion : Le modèle est très stable dans le temps.")
    else:
        print("  > Conclusion : Attention, instabilité structurelle détectée.")

    
    # 4. ----------Modèle HJM (Auto-Encodeur, Approche Non-Linéaire)--------------------
    
    try:
        rmse_test, var_capture_test, ae_factors, data_diff_scaled = extraction_facteurs_autoencoder(df_clean, n_components=3, epochs=100)
        
        print("\n[HJM/Auto-encodeur] Calibration (Approche Deep Learning) :")
        print(f" - Erreur de Reconstruction (RMSE) sur TEST : {rmse_test:.6f}")
        print(f" - Variance Capturée par 3 facteurs sur TEST : {var_capture_test:.2%}")

        # 2. Recalibration PCA sur les NIVEAUX des taux
        pca_diff = PCA(n_components=3)
        pca_diff.fit(data_diff_scaled)
        pca_diff_factors = pca_diff.transform(data_diff_scaled)
        pca_f1 = pca_diff_factors[:, 0]
        
        # --- Trouver le Facteur AE le plus corrélé au PCA F1 (Facteur de Niveau) ---
        
        # Calculer la corrélation absolue entre PCA F1 et chaque facteur AE
        # On utilise ae_factors qui est normalisé (moyenne 0, std 1)
        correlations = [np.abs(np.corrcoef(pca_f1, ae_factors[:, k])[0, 1]) for k in range(3)]
        best_factor_index = np.argmax(correlations)
        best_correlation = correlations[best_factor_index]
        
        # 3.1. Préparer le facteur AE à tracer
        ae_f_best = ae_factors[:, best_factor_index]
        
        # 3.2. Ajustement du signe pour l'alignement visuel (appliqué au meilleur facteur trouvé)
        # L'ajustement ne devrait plus être nécessaire si la corrélation est déjà très haute (proche de 1)
        # mais on garde la logique de signe pour une superposition parfaite.
        if np.corrcoef(pca_f1, ae_f_best)[0, 1] < 0:
            ae_f_best = -ae_f_best 
            
        print(f"Alignement : AE Facteur {best_factor_index + 1} sélectionné (Corrélation abs : {best_correlation:.4f})")
        
        # 4. Tracé de la Comparaison
        plt.figure(figsize=(12, 7))
        
        date_diff = data_diff.index
        # Tracé du Facteur PCA
        plt.plot(date_diff, pca_f1, 
                    label=f'PCA Facteur 1  - Var Expliquée: {pca_diff.explained_variance_ratio_[0]:.2%}', 
                    color='red', 
                    linestyle='--')
                    
        # Tracé du MEILLEUR Facteur AE trouvé (normalisé)
        plt.plot(date_diff, ae_f_best, 
                    label=f'AE Facteur {best_factor_index + 1} (Niveau) - Reconstruction non-linéaire', 
                    color='blue')
                    
        plt.title("Comparaison du Facteur de Niveau : PCA Linéaire vs Auto-Encodeur Non-Linéaire")
        plt.xlabel("Date")
        plt.ylabel("Valeur du Facteur (Normalisé)")
        plt.legend()
        plt.grid(True)
        plt.show()

        print("\n--- Fin ---")

    except Exception as e:
        print(f"\n[HJM - Autoencoder] Erreur : {e}")
    

# =============================================================================
# 7. BLOC D'EXÉCUTION (MAIN)
# =============================================================================

if __name__ == "__main__":

    # Ce bloc permet d'exécuter le script directement comme demandé.
    
     analyser()
            