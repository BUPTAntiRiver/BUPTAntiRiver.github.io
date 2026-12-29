I'm reading this book: [link](https://perso.ens-lyon.fr/jean-michel.muller/Handbook.html)

# Definitions and Basic Notations

## Floating-Point Numbers

### Main definitions

A floating point format is (partially) defined by four integers:

- a *radix* (or *base*) $\beta\geq 2$;
- a *precision* $p\geq 2$ (roughly speaking, $p$ is the number of "significant digits", which is the digits representing significand, of the representation);
- two *extremal exponents* $e_{\min}$ and $e_{\max}$ such that $e_{\min}<e_{\max}$. In all practical cases, $e_{\min}<0<e_{\max}$ and with all formats specified by the IEEE 754 standard, $e_{\min}=1-e_{\max}$.

A finite floating point number in such format is a number $x$ for which there exists at least one representation $(M,e)$ such that

$$
	x=M\cdot\beta^{e-p+1}
$$

where

- $M$ is an integer such that $\left| M \right|\leq \beta^{p} - 1$, called the *integral significand* of the representation of $x$;
- $e$ is an integer such that $e_{\min}\leq e\leq e_{\max}$, called the *exponent* of the representation of $x$.

The number

$$
	\beta^{e-p+1}
$$

from previous equation is called the *quantum* of the representation of $x$. And call the exponent number as *quantum exponent*.

Another way to express the same floating-point number $x$ is by using the triple $(s,m,e)$, which is probably more familiar with those people who have learned operating systems

$$
	x=(-1)^{s}\cdot m\cdot\beta^{e}
$$

where

- $e$ is the same as before;
- $m=\left| M \right|\cdot\beta^{1-p}$ is called the *normal significand* or simply *significand*. It has one digit before the radix point, and at most $1-p$ digits after;
- $s\in \left\{ 0,1 \right\}$ is the sign bit of $x$.

![[floating-point example.png]]

When $x$ is a **nonzero** arbi trary real number and **not exactly representable** in a given floating-point format, we will call *infinitely precise significand* of $x$ the number

$$
\frac{x}{\beta^{\lfloor \log_{\beta} \left| x \right| \rfloor }}.
$$

### Normalized representations, normal and subnormal numbers

Suppose we have $x$, $x'$, and $m'=\beta m,e'=e-1$, which means we have two different representations of the same number. To provide uniqueness, we only accept the one with minimal $e$ but still greater than or equal to $e_{\min}$, the number after this operation is called a *normalized representation*. You can imagine that we are **shifting the radix dot towards right**.

For any non-zero number, it always has a non-zero digit in $m$. Since $\left| m \right| < \beta$, when the radix dot reaches the non-zero digit, we stop shifting, or $\left| m \right|$ will be greater than or equal to $\beta$. So, one form of the normalized representations is $1\leq \left| m \right|<\beta$, we call it a *normal* number.

But there is another situation, which is we run out of shift chances, in other words, we reached $e_{\min}$ before the radix dot reaches the first non-zero digit. In this case, we always have $e=e_{\min},\left| m \right|<1$, we call it a *subnormal* number. The special case of zero will be dealt later.

In radix 2, the first digit of the significand of a normal number is always a `1`, and the first digit of the significand of a subnormal number is always a `0`. If we have a **special encoding** (in practice, in the exponent field) that tells us if a number is normal or subnormal, there is no need to store the first bit of its significand. We call it *leading bit convention*, or *implicit bit convention*, or *hidden bit convention*. Also for those remaining bits look like $.m_{1}m_{2}\dots m_{p-1}$ we call them the *trailing significand* or the *fraction*.