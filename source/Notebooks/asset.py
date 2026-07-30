"""
Lab 7: Empirical Asset Pricing & Machine Learning
From the Equity Premium Puzzle to the Factor Zoo

This lab demonstrates the evolution of asset pricing from theoretical failure
to empirical success to machine learning solutions.

Author: For AI for Economists Course
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# Optional imports (will provide fallbacks)
try:
    import pandas_datareader.data as web
    import yfinance as yf
    HAS_DATA_LIBS = True
except ImportError:
    print("⚠️ Install data libraries: pip install pandas-datareader yfinance")
    HAS_DATA_LIBS = False

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


# =============================================================================
# PART 1: THE EQUITY PREMIUM PUZZLE
# =============================================================================

class EquityPremiumPuzzle:
    """
    Demonstrates the Equity Premium Puzzle using Hansen-Jagannathan bounds.
    
    The puzzle: To match observed stock returns, consumption-based models
    require implausibly high risk aversion (γ > 30), when experimental
    evidence suggests γ ∈ [1, 5].
    """
    
    def __init__(self):
        # Use Mehra-Prescott (1985) stylized facts
        # These are remarkably robust across different sample periods
        self.mu_c = 0.018      # Mean consumption growth (1.8%)
        self.sigma_c = 0.036   # Std of consumption growth (3.6%)
        self.mu_m = 0.0698     # Mean market return (7%)
        self.rf = 0.008        # Risk-free rate (0.8%)
        self.sigma_m = 0.165   # Std of market return (16.5%)
        
    def calculate_puzzle(self):
        """
        Calculate the implied risk aversion needed to match the data.
        
        Theory: In a consumption-based model with CRRA utility,
        σ(M) / E[M] ≈ γ × σ(Δlog C)
        
        Hansen-Jagannathan bound requires:
        σ(M) / E[M] ≥ Sharpe Ratio = (E[R_m] - R_f) / σ(R_m)
        
        Therefore: γ ≥ Sharpe Ratio / σ(Δlog C)
        """
        equity_premium = self.mu_m - self.rf
        sharpe_ratio = equity_premium / self.sigma_m
        implied_gamma = sharpe_ratio / self.sigma_c
        
        print("\n" + "="*70)
        print("THE EQUITY PREMIUM PUZZLE")
        print("="*70)
        print("\n📊 OBSERVED DATA (Annual, US 1889-1978):\n")
        print(f"   Mean Consumption Growth:  {self.mu_c*100:6.2f}%")
        print(f"   Std Consumption Growth:   {self.sigma_c*100:6.2f}%")
        print(f"   Mean Stock Return:        {self.mu_m*100:6.2f}%")
        print(f"   Risk-Free Rate:           {self.rf*100:6.2f}%")
        print(f"   Std Stock Return:         {self.sigma_m*100:6.2f}%")
        
        print("\n🎯 KEY CALCULATIONS:\n")
        print(f"   Equity Premium:           {equity_premium*100:6.2f}%")
        print(f"   Sharpe Ratio:             {sharpe_ratio:6.3f}")
        print(f"   IMPLIED Risk Aversion:    {implied_gamma:6.1f}")
        
        print("\n💡 THE PUZZLE:\n")
        print(f"   Experimental evidence suggests γ ∈ [1, 5]")
        print(f"   Our model requires γ = {implied_gamma:.1f}")
        print(f"   This is {implied_gamma/5:.1f}× too high!")
        print(f"\n   Consumption is too SMOOTH to explain volatile stock returns.")
        print("="*70 + "\n")
        
        return {
            'equity_premium': equity_premium,
            'sharpe_ratio': sharpe_ratio,
            'implied_gamma': implied_gamma
        }
    
    def plot_hj_bound(self):
        """Visualize the Hansen-Jagannathan bound and feasible region."""
        fig, ax = plt.subplots(figsize=(12, 7))
        
        gammas = np.linspace(0, 50, 500)
        model_sdf_vol = gammas * self.sigma_c
        required_vol = (self.mu_m - self.rf) / self.sigma_m
        
        # Plot model prediction
        ax.plot(gammas, model_sdf_vol, 'b-', linewidth=3,
                label=r'Consumption Model: $\sigma(M) = \gamma \cdot \sigma(\Delta c)$')
        
        # Plot HJ bound
        ax.axhline(required_vol, color='red', linestyle='--', linewidth=2.5,
                   label=f'HJ Bound (Required): {required_vol:.3f}')
        
        # Shade regions
        ax.fill_between(gammas, 0, required_vol,
                        where=(model_sdf_vol < required_vol),
                        color='red', alpha=0.15, label='Infeasible (Puzzle Region)')
        ax.fill_between(gammas, required_vol, 1.2,
                        where=(model_sdf_vol >= required_vol),
                        color='green', alpha=0.15, label='Feasible Region')
        
        # Mark plausible gamma range
        ax.axvspan(1, 5, color='blue', alpha=0.1)
        ax.text(3, required_vol * 1.4, 'Plausible γ\n(Evidence: 1-5)',
                ha='center', fontsize=11, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Mark implied gamma
        implied_gamma = required_vol / self.sigma_c
        ax.axvline(implied_gamma, color='orange', linestyle=':', linewidth=2.5,
                   label=f'Implied γ = {implied_gamma:.1f}')
        
        ax.set_xlabel(r'Risk Aversion Coefficient ($\gamma$)', fontsize=13)
        ax.set_ylabel(r'Volatility of SDF: $\sigma(M)/E[M]$', fontsize=13)
        ax.set_title('The Equity Premium Puzzle: Why We Need Implausibly High Risk Aversion',
                     fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 1.0)
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/EPP_Visualization.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Saved: EPP_Visualization.png")


# =============================================================================
# PART 2: FAMA-FRENCH 3-FACTOR MODEL
# =============================================================================

class FamaFrench:
    """
    Implements the Fama-French 3-factor model.
    
    Instead of using consumption, we proxy the SDF using portfolio returns:
    - Market factor (Mkt-RF): Overall market exposure
    - Size factor (SMB): Small minus Big cap stocks
    - Value factor (HML): High minus Low book-to-market
    
    The model: R_i - R_f = α + β_m(R_m - R_f) + β_s·SMB + β_h·HML + ε
    """
    
    def __init__(self, start='2015-01-01', end='2023-12-31'):
        self.start = start
        self.end = end
        self.ff_data = None
        self.stock_data = {}
        self.models = {}
    
    def fetch_ff_factors(self):
        """Download Fama-French factors from Ken French's data library."""
        print("\n📥 Fetching Fama-French factors from Ken French Data Library...")
        
        if not HAS_DATA_LIBS:
            print("   ⚠️ Data libraries not available. Using synthetic data.")
            self._create_synthetic_factors()
            return False
        
        try:
            ff_dict = web.DataReader('F-F_Research_Data_Factors', 'famafrench',
                                     start=self.start, end=self.end)
            self.ff_data = ff_dict[0] / 100.0  # Convert to decimals
            
            print(f"   ✓ Retrieved {len(self.ff_data)} months of data")
            print(f"   ✓ Factors: {list(self.ff_data.columns)}")
            
            # Summary statistics
            print("\n   📊 Factor Premiums (Annualized):")
            for col in ['Mkt-RF', 'SMB', 'HML']:
                if col in self.ff_data.columns:
                    mean_annual = self.ff_data[col].mean() * 12 * 100
                    std_annual = self.ff_data[col].std() * np.sqrt(12) * 100
                    print(f"      {col:8s}: {mean_annual:6.2f}% ± {std_annual:5.2f}%")
            
            return True
        except Exception as e:
            print(f"   ❌ Error: {e}")
            self._create_synthetic_factors()
            return False
    
    def _create_synthetic_factors(self):
        """Fallback: create synthetic factor data."""
        dates = pd.date_range(self.start, self.end, freq='M')
        n = len(dates)
        self.ff_data = pd.DataFrame({
            'Mkt-RF': np.random.normal(0.006, 0.04, n),
            'SMB': np.random.normal(0.002, 0.03, n),
            'HML': np.random.normal(0.003, 0.025, n),
            'RF': np.random.uniform(0.001, 0.003, n)
        }, index=dates.to_period('M'))
    
    def fetch_stock(self, ticker):
        """Download individual stock data."""
        print(f"\n📥 Fetching {ticker} from Yahoo Finance...")
        
        if not HAS_DATA_LIBS:
            print("   ⚠️ Using synthetic stock data.")
            self._create_synthetic_stock(ticker)
            return False
        
        try:
            data = yf.download(ticker, start=self.start, end=self.end, progress=False)
            if len(data) == 0:
                raise ValueError(f"No data for {ticker}")
            
            # Calculate monthly returns
            data['Return'] = data['Adj Close'].pct_change()
            monthly = data['Return'].resample('M').apply(lambda x: (1 + x).prod() - 1)
            monthly.index = monthly.index.to_period('M')
            
            # Merge with factors
            merged = pd.concat([monthly.rename(ticker), self.ff_data], axis=1).dropna()
            merged[f'{ticker}_excess'] = merged[ticker] - merged['RF']
            
            self.stock_data[ticker] = merged
            print(f"   ✓ Retrieved {len(merged)} months")
            print(f"   ✓ Mean return: {merged[ticker].mean()*1200:.2f}% annually")
            print(f"   ✓ Volatility: {merged[ticker].std()*np.sqrt(12)*100:.2f}% annually")
            return True
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            self._create_synthetic_stock(ticker)
            return False
    
    def _create_synthetic_stock(self, ticker):
        """Create synthetic stock returns."""
        if self.ff_data is None:
            return
        
        # Generate returns correlated with factors
        beta_m, beta_s, beta_h = 1.2, 0.3, -0.2
        alpha = 0.001
        
        returns = (alpha + 
                  beta_m * self.ff_data['Mkt-RF'] +
                  beta_s * self.ff_data['SMB'] +
                  beta_h * self.ff_data['HML'] +
                  np.random.normal(0, 0.03, len(self.ff_data)))
        
        merged = self.ff_data.copy()
        merged[ticker] = returns
        merged[f'{ticker}_excess'] = returns - merged['RF']
        self.stock_data[ticker] = merged
    
    def estimate_model(self, ticker):
        """Estimate 3-factor model via OLS."""
        if ticker not in self.stock_data:
            print(f"❌ No data for {ticker}")
            return None
        
        data = self.stock_data[ticker]
        Y = data[f'{ticker}_excess']
        X = sm.add_constant(data[['Mkt-RF', 'SMB', 'HML']])
        
        model = sm.OLS(Y, X).fit()
        self.models[ticker] = model
        return model
    
    def print_results(self, ticker):
        """Print detailed regression results with interpretation."""
        if ticker not in self.models:
            print(f"❌ No model for {ticker}")
            return
        
        model = self.models[ticker]
        
        print("\n" + "="*70)
        print(f"FAMA-FRENCH 3-FACTOR MODEL: {ticker}")
        print("="*70)
        
        print("\n📐 MODEL:")
        print(f"   R_{ticker} - R_f = α + β_Mkt·(R_m - R_f) + β_SMB·SMB + β_HML·HML + ε")
        
        print("\n📊 ESTIMATES:\n")
        params = model.params
        tvals = model.tvalues
        pvals = model.pvalues
        
        # Alpha
        alpha_annual = params['const'] * 12 * 100
        sig = "***" if pvals['const'] < 0.01 else ("**" if pvals['const'] < 0.05 else "*" if pvals['const'] < 0.1 else "")
        print(f"   Alpha (α):       {params['const']:7.4f}  (t={tvals['const']:6.2f}){sig}")
        print(f"                    → {alpha_annual:+.2f}% per year")
        if abs(tvals['const']) < 2:
            print(f"                    → Not significant: factors explain returns well!")
        
        # Betas
        print()
        for factor in ['Mkt-RF', 'SMB', 'HML']:
            sig = "***" if pvals[factor] < 0.01 else ("**" if pvals[factor] < 0.05 else "*" if pvals[factor] < 0.1 else "")
            print(f"   β_{factor:7s}:    {params[factor]:7.4f}  (t={tvals[factor]:6.2f}){sig}")
        
        print(f"\n   R²:              {model.rsquared:.4f}")
        print(f"   Adj. R²:         {model.rsquared_adj:.4f}")
        print(f"   Observations:    {int(model.nobs)}")
        
        print("\n💡 INTERPRETATION:\n")
        
        # Market beta
        beta_m = params['Mkt-RF']
        if beta_m > 1.2:
            print(f"   • AGGRESSIVE: β_Mkt = {beta_m:.2f} > 1 (amplifies market)")
        elif beta_m < 0.8:
            print(f"   • DEFENSIVE: β_Mkt = {beta_m:.2f} < 1 (dampens market)")
        else:
            print(f"   • NEUTRAL: β_Mkt = {beta_m:.2f} ≈ 1 (tracks market)")
        
        # Size
        beta_s = params['SMB']
        if abs(beta_s) > 0.2:
            if beta_s > 0:
                print(f"   • SMALL-CAP tilt: β_SMB = {beta_s:+.2f}")
            else:
                print(f"   • LARGE-CAP tilt: β_SMB = {beta_s:+.2f}")
        
        # Value
        beta_h = params['HML']
        if abs(beta_h) > 0.2:
            if beta_h > 0:
                print(f"   • VALUE tilt: β_HML = {beta_h:+.2f}")
            else:
                print(f"   • GROWTH tilt: β_HML = {beta_h:+.2f}")
        
        r2_pct = model.rsquared * 100
        print(f"\n   • Factors explain {r2_pct:.1f}% of return variation")
        print(f"   • Remaining {100-r2_pct:.1f}% is firm-specific risk")
        
        print("="*70 + "\n")
    
    def plot_results(self, ticker):
        """Visualize factor model fit."""
        if ticker not in self.models:
            return
        
        model = self.models[ticker]
        data = self.stock_data[ticker]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Actual vs Fitted
        ax1 = axes[0, 0]
        actual = data[f'{ticker}_excess'] * 100
        fitted = model.fittedvalues * 100
        
        ax1.plot(actual.index.to_timestamp(), actual, 'o-',
                 label='Actual', alpha=0.6, markersize=3)
        ax1.plot(fitted.index.to_timestamp(), fitted, 's-',
                 label='Model Fit', alpha=0.6, markersize=3)
        ax1.axhline(0, color='k', linestyle='--', alpha=0.3)
        ax1.set_ylabel('Excess Return (%)')
        ax1.set_title(f'Actual vs Fitted (R² = {model.rsquared:.3f})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Scatter plot
        ax2 = axes[0, 1]
        ax2.scatter(fitted, actual, alpha=0.6)
        mn, mx = min(fitted.min(), actual.min()), max(fitted.max(), actual.max())
        ax2.plot([mn, mx], [mn, mx], 'r--', label='Perfect Fit', linewidth=2)
        ax2.set_xlabel('Fitted (%)')
        ax2.set_ylabel('Actual (%)')
        ax2.set_title('Model Fit Quality')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Residuals
        ax3 = axes[1, 0]
        residuals = model.resid * 100
        ax3.scatter(fitted.index.to_timestamp(), residuals, alpha=0.6)
        ax3.axhline(0, color='r', linestyle='--', linewidth=2)
        ax3.set_ylabel('Residuals (%)')
        ax3.set_title('Residual Plot')
        ax3.grid(True, alpha=0.3)
        
        # 4. Factor loadings
        ax4 = axes[1, 1]
        factors = ['Mkt-RF', 'SMB', 'HML']
        betas = [model.params[f] for f in factors]
        colors = ['red' if b > 0 else 'blue' for b in betas]
        bars = ax4.bar(factors, betas, color=colors, alpha=0.7, edgecolor='black')
        ax4.axhline(0, color='k', linewidth=1)
        ax4.axhline(1, color='gray', linestyle='--', alpha=0.5)
        ax4.set_ylabel('Factor Loading (β)')
        ax4.set_title('Factor Exposures')
        ax4.grid(True, alpha=0.3, axis='y')
        
        for bar, beta in zip(bars, betas):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{beta:.3f}', ha='center', 
                    va='bottom' if height > 0 else 'top')
        
        plt.suptitle(f'Fama-French Model: {ticker}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'/mnt/user-data/outputs/FF_Model_{ticker}.png', 
                    dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Saved: FF_Model_{ticker}.png")


# =============================================================================
# PART 3: MACHINE LEARNING - TAMING THE FACTOR ZOO
# =============================================================================

class FactorZoo:
    """
    Demonstrates how Lasso regression can separate true factors from noise.
    
    The problem: With 400+ proposed factors in the literature, which are real?
    
    The solution: Lasso's L1 penalty automatically sets unimportant 
    coefficients to exactly zero, performing variable selection.
    """
    
    def __init__(self, stock_data, ticker, n_noise=50):
        self.data = stock_data.copy()
        self.ticker = ticker
        self.n_noise = n_noise
        self.true_factors = ['Mkt-RF', 'SMB', 'HML']
        self.X_zoo = None
        self.Y = None
        self.results = {}
    
    def create_zoo(self):
        """Create synthetic factor zoo (real factors + noise)."""
        print(f"\n🦁 Creating Factor Zoo...")
        print(f"   • True factors: {len(self.true_factors)}")
        print(f"   • Noise factors: {self.n_noise}")
        print(f"   • Total: {len(self.true_factors) + self.n_noise} factors")
        
        np.random.seed(42)
        n = len(self.data)
        
        # Generate correlated noise (realistic)
        common = np.random.normal(0, 0.02, (n, 5))
        loadings = np.random.uniform(-1, 1, (5, self.n_noise))
        noise = 0.3 * (common @ loadings) + 0.7 * np.random.normal(0, 0.015, (n, self.n_noise))
        
        noise_names = [f'Noise_{i+1}' for i in range(self.n_noise)]
        noise_df = pd.DataFrame(noise, columns=noise_names, index=self.data.index)
        
        self.X_zoo = pd.concat([self.data[self.true_factors], noise_df], axis=1)
        self.Y = self.data[f'{self.ticker}_excess']
        
        print(f"\n   ⚠️ Challenge: {self.X_zoo.shape[1]} predictors, {len(self.Y)} observations")
        print(f"   ⚠️ Ratio: {self.X_zoo.shape[1]/len(self.Y):.2f} (OLS will overfit!)")
    
    def compare_methods(self, alphas=[0.0001, 0.001, 0.005]):
        """Compare OLS vs Lasso at different regularization strengths."""
        print("\n" + "="*70)
        print("COMPARING METHODS: OLS vs LASSO")
        print("="*70)
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.X_zoo)
        X_scaled_df = pd.DataFrame(X_scaled, columns=self.X_zoo.columns)
        
        # OLS (will be problematic)
        print("\n🔍 Method 1: Standard OLS")
        try:
            X_ols = sm.add_constant(X_scaled_df)
            model_ols = sm.OLS(self.Y, X_ols).fit()
            
            coefs = model_ols.params.drop('const')
            n_nonzero = len(coefs)
            true_sig = sum(model_ols.pvalues[f] < 0.05 for f in self.true_factors)
            
            self.results['OLS'] = {
                'n_nonzero': n_nonzero,
                'n_true_sig': true_sig,
                'r2': model_ols.rsquared,
                'adj_r2': model_ols.rsquared_adj,
                'coefs': coefs
            }
            
            print(f"   • Variables used: {n_nonzero}/{len(coefs)}")
            print(f"   • True factors significant: {true_sig}/{len(self.true_factors)}")
            print(f"   • R²: {model_ols.rsquared:.4f}")
            print(f"   • Adj R²: {model_ols.rsquared_adj:.4f}")
            print(f"   ⚠️ Notice: R² > Adj R² indicates overfitting!")
            
        except Exception as e:
            print(f"   ❌ OLS Failed: {str(e)[:50]}")
            self.results['OLS'] = None
        
        # Lasso at different alphas
        for alpha in alphas:
            print(f"\n🔍 Method 2: Lasso (λ = {alpha})")
            
            lasso = Lasso(alpha=alpha, max_iter=10000, random_state=42)
            lasso.fit(X_scaled, self.Y)
            
            coefs = pd.Series(lasso.coef_, index=self.X_zoo.columns)
            nonzero = coefs[coefs != 0]
            true_selected = [f for f in self.true_factors if coefs[f] != 0]
            noise_selected = [f for f in nonzero.index if f not in self.true_factors]
            
            # R²
            y_pred = lasso.predict(X_scaled)
            r2 = 1 - np.sum((self.Y - y_pred)**2) / np.sum((self.Y - self.Y.mean())**2)
            
            self.results[f'Lasso_{alpha}'] = {
                'n_nonzero': len(nonzero),
                'true_selected': true_selected,
                'noise_selected': noise_selected,
                'r2': r2,
                'coefs': coefs
            }
            
            print(f"   • Variables selected: {len(nonzero)}/{len(coefs)}")
            print(f"   • True factors: {len(true_selected)}/{len(self.true_factors)}")
            if true_selected:
                print(f"     → {', '.join(true_selected)}")
            print(f"   • Noise factors: {len(noise_selected)}/{self.n_noise}")
            print(f"   • R²: {r2:.4f}")
            print(f"   ✓ Sparsity: {100*(1-len(nonzero)/len(coefs)):.1f}% set to zero")
        
        print("\n" + "="*70)
    
    def plot_comparison(self):
        """Visualize Lasso variable selection."""
        if not self.results:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 1. Coefficient magnitudes (best Lasso)
        ax1 = axes[0]
        
        lasso_keys = [k for k in self.results.keys() if 'Lasso' in k]
        if lasso_keys:
            best_key = lasso_keys[0]
            coefs = self.results[best_key]['coefs'].abs().sort_values(ascending=False)
            
            # Color: red for true, grey for noise
            colors = ['red' if f in self.true_factors else 'lightgrey' for f in coefs.index]
            
            # Plot top 20
            top20 = coefs.head(20)
            colors20 = colors[:20]
            
            ax1.bar(range(len(top20)), top20, color=colors20, alpha=0.7, edgecolor='black')
            ax1.set_xlabel('Factor (Sorted by |Coefficient|)')
            ax1.set_ylabel('|Coefficient|')
            ax1.set_title('Lasso Variable Selection: Signal vs Noise')
            
            from matplotlib.patches import Patch
            ax1.legend(handles=[
                Patch(color='red', label='True Factors (Fama-French)'),
                Patch(color='lightgrey', label='Noise Factors')
            ])
            ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. Method comparison
        ax2 = axes[1]
        
        methods = []
        n_vars = []
        n_true = []
        r2s = []
        
        for key, result in self.results.items():
            if result is None:
                continue
            methods.append(key)
            
            if 'Lasso' in key:
                n_vars.append(result['n_nonzero'])
                n_true.append(len(result['true_selected']))
                r2s.append(result['r2'])
            else:
                n_vars.append(result['n_nonzero'])
                n_true.append(result['n_true_sig'])
                r2s.append(result['adj_r2'])
        
        x = np.arange(len(methods))
        width = 0.25
        
        ax2.bar(x - width, n_vars, width, label='Total Vars', alpha=0.7)
        ax2.bar(x, n_true, width, label='True Factors', alpha=0.7)
        ax2.bar(x + width, [r*100 for r in r2s], width, label='R²×100', alpha=0.7)
        
        ax2.set_ylabel('Count / R²×100')
        ax2.set_title('Method Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(methods, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/Lasso_Factor_Selection.png',
                    dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Saved: Lasso_Factor_Selection.png")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Run all three parts of the lab."""
    
    print("\n" + "="*70)
    print("LAB 7: EMPIRICAL ASSET PRICING & MACHINE LEARNING")
    print("From Theory to Data to Algorithms")
    print("="*70)
    
    # PART 1: Equity Premium Puzzle
    print("\n\n### PART 1: THE EQUITY PREMIUM PUZZLE ###\n")
    epp = EquityPremiumPuzzle()
    results_epp = epp.calculate_puzzle()
    epp.plot_hj_bound()
    
    # PART 2: Fama-French
    print("\n\n### PART 2: FAMA-FRENCH 3-FACTOR MODEL ###\n")
    ff = FamaFrench(start='2015-01-01', end='2023-12-31')
    ff.fetch_ff_factors()
    
    # Analyze Apple
    if ff.fetch_stock('AAPL'):
        ff.estimate_model('AAPL')
        ff.print_results('AAPL')
        ff.plot_results('AAPL')
    
    # PART 3: Factor Zoo
    if 'AAPL' in ff.stock_data:
        print("\n\n### PART 3: MACHINE LEARNING - THE FACTOR ZOO ###\n")
        zoo = FactorZoo(ff.stock_data['AAPL'], 'AAPL', n_noise=50)
        zoo.create_zoo()
        zoo.compare_methods(alphas=[0.0001, 0.001, 0.005])
        zoo.plot_comparison()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY: THE EVOLUTION OF ASSET PRICING")
    print("="*70)
    print("\n1. THE PROBLEM (1985):")
    print("   Consumption-based models require γ ≈ 30 to match data")
    print("   But experiments show γ ∈ [1,5]. This is the EPP.")
    print("\n2. THE FIX (1993):")
    print("   Use portfolio returns as factors instead of consumption")
    print("   Fama-French 3-factor model explains 70-90% of returns")
    print("\n3. THE MODERN CHALLENGE (2015+):")
    print("   400+ factors proposed → most are spurious")
    print("   Machine learning (Lasso) separates signal from noise")
    print("\n💡 LESSON: When theory fails, let data guide us.")
    print("   But beware overfitting! Regularization is essential.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()