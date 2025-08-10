# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 11:48:29 2025

@author: Youssef
"""

"""
modele de pricing qui generalide BlackNScholes en introduisant une volatilite stochastique 
contrairement a BNS qui admet une volatilite constante
on rappelle que la volatilite est un indicateur de la variation des prix d'un actif
elle indique la stabilite ou non des rendements'
 volatilite stochastique evolution imprevisible de la volatilite dun actif financier
 elle suit lequation du modele sto
Heston nous permet de reproduire le smile de volatilite observe sur les marches
"""

import nump as np
from scipy.integrate import quad 
from scipy.optimize import minimize
import matplotlib.pyplot as plt

#prix d'un modele europeen avec le modele Heston

def heston_price(S0, k, T, r, kappa, theta, xi, rho, v0, callput='call'):
    def fonction_caracteristique(phi, j):
        #parametre pour P1 et P2 (j=2)
        if j==1:
            u=0.5
            b=kappa-rho*xi
        else :
            u=-0.5
            b=kappa
        #1j c le nombre complexe i    
        d= np.sqrt((rho*xi*phi*1j-b)**2 - xi**2 *(2*u*phi*1j-phi**2))
        #d determine la dynamique de la volatilite sto dans le plan complexe
        g= (b-rho*xi*phi*1j+d)/(b-rho*xi*phi*1j-d)
        #permet dexprimer la solution de EDS sous forme exp fermee
        C= r*phi*1j*T+(kappa*theta/xi**2)*((b-rho*xi*phi*1j+d)*T-2*np.log(1-g*np.exp(d*T))/(1-g))
        #decrit evolution temporelle de la fonction caracteristique
        D= ((b-rho*xi*phi*1j+d/xi**2)*((1-np.exp(d*T))/(1-g*np.exp(d*T)))) #capture leffet de la volatilite sto vt sur la fonction caracteristique
        #d,g,C,D apparaissent dans la fonction caracteristique du modele pour calculer les proba P1 et P2 necessaire au pricing des option
        return np.exp(C+D*v0+1j*phi*np.log(S0))
    
    def P(j):
        intergrand=lambda phi: np.real(np.exp(-1j*phi*np.log(k))*fonction_caracteristique(phi, j)/(1j*phi))
        return 0.5+(1/np.pi)*quad( intergrand, 1e-15,100)[0]
        #quad fonction de scipy.intergrate pour calculer une integrale nemerique
        #1e-15,100 les bornes 
        
        P1, P2= P(1), P(2)
        call_price=S0*P1-k*np.exp(-r*T)*P2
        return call_price if callput=='call' else call_price-S0+k*np.exp(-r*T)
    
    """ on se propose maintenant de calibrer les parametres"""
    
def calibrate_heston(market_prices, strikes, S0, T, r):
    #calibre les parametres sur les prix du marche
    def error_function(params):#va calculer lerreur quadratique genere par le modele(model prices) et les prix observes sur le marche(market prices)
        kappa, theta, xi, rho, v0 = params
        #kappa vitesse de retour a la moyenne de la volatilite
        #theta volatilite long terme
        #xi ou sigma volatilite de la volatilite
        #rho correlation entre le prix des actifs et leur volatilite
        model_prices= [heston_price(S0, k, T, r, kappa, theta, xi, rho, v0) for k in strikes]
        return np.sum((np.array(model_prices)-np.array(market_prices))**2) 
    #retourne la somme des erreurs quadratique entre prix des modeles et des marches
    """pour chaque strike K dans strikes le modele calcule un prix historique avec hetson price
        lerreur est mesuree par la somme des carres des ecarts entre les prix modeles et les prix marche
    """
    
    #guess initial et contraintes
    initial_guess=[1.0, 0.04, 0.1, -0.5, 0.04 ]
    bounds=[(0.01,10), (0.01,1),(0.01,1),(-0.99,0.99,0.01,1)]
    result = minimize(error_function, initial_guess, bounds=bounds, method='L-BFGS-B')
    return result.x
"""
calibre les parametres du modele he Heston en minimisant lerreur entre prix du modele et prix du marche
"""
"""
parametres error_function retourne lerreur a minimiser
 initial_guess valeur initiales pour [kappa, theta, xi, rho, v0]
 bounds borne pour chaque parametre
 methode est une methode d'optimisation'
"""

#EXEMPLE AVEC DONNEES SIMULEES
if __name__=="_main_" :
    #parametre
        S0=100
        strikes = np.linespace(80, 120, 10) #◘ca va creer un tableau de strikesregulierement espace entre 80 et 120
        T=1.0
        r=0.05
        #pris de marche simules avec bruit
        true_params=[2.0, 0.04,0.3,-0.7,0.04]
        """
        kappa=2.0 vitesse de retour a la moyenne de la volatilite
        theta=0.04 volatilite a long terme
        xi=0.3 vol vol
        rho=-0.7correlation entre le sous jacent et sa volatilite
        v0=0.04 volatilite initiale
        """
        market_prices=[heston_price(S0, k, T, r, *true_params) + np.random.normal(0, 0.5) for k in strikes]
        #un ajoute un bruit gaussien avec np.random.normal(moyenne=0 ecarttype=0.5)
        #on rappelle qu'un bruit gaussien est une perturbation aleatoire pour simuler des ecarts entre les prix theo et ceuc du marche
        
        
        #calibration
        fitted_params=calibrate_heston(market_prices, strikes, S0, T, r)
        print(f"parametre calibres kappa={fitted_params[0]:.f}, xi={fitted_params[2]:.2f}, rho={fitted_params[3]:.f}, v0={fitted_params[4]:.2f}")
        #le f permet dinserer directement des variables dans le print avec {variable}
        #les :.xf defini le nombre de decimal apres la virgule
        
        #visualisation
        plt.figure(figsize=(10, 6))
        plt.plot(strikes, market_prices, 'o', label='prix marche')
        plt.plot(strikes,[heston_price(S0, k, T, r, *fitted_params) for k in strikes], label='prix heston')
        plt.xlabel('strike')
        plt.ylabel('prix du call')
        plt.legend()
        plt.title('calibration du modele de Heston') 
        plt.show()
        
        