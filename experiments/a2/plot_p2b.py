"""P2(b): quadratic loss contours with eta*lambda=eta_opt*lambda_opt.

Uses cached P2(a) measurements. Run: python -m experiments.a2.plot_p2b
"""
from experiments.a2.plot_p2a_contours import main

if __name__ == '__main__':
    main(product_contours=True)
