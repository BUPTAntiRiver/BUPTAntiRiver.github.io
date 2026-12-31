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

### A note on underflow

The word "underflow" can be ambiguous. For naive understanding, it means that the exact result of an arithmetic operation has an absolute value below the smallest nonzero *representable* number (with subnormal number, it is $\beta^{e_{\min}-p+1}$). But what really matters is that **when the result returned is subnormal and inexact**, the result **might be significantly less accurate**, so an underflow is assigned.

There are actually two detailed version of this definition, but they extremely rarely disagree, so I won't mention it here.

### Special floating-point data

To make floating-point a closed system, we need to handle some unsolved cases, they are previously mentioned $0$, `NaN` (not a number) when you do an invalid operation, $\infty$ to cope with values whose magnitude larger than maximum representable number, $+\infty$, $-\infty$, $+0$, $-0$.

## Rounding

### Rounding functions

In general, the result of an operation (or function) on floating-point numbers is not exactly representable in the system being used, so it has to be *rounded*. So when computing $a+b$ our returned result is actually $\circ(a+b)$, where $\circ$ is a *rounding function*. There are many rounding functions like rounding downwards, upwards, toward zero, nearest even (for tie breaking), nearest odd.

When the computed result of a function is always the same as the rounded result of an infinite precision and unlimited range real same function, one says that the function is *correctly rounded*, or *exactly rounded*.

### Useful properties

The five rounding functions presented above is *nondecreasing function*, if $x\leq y$, then $\circ(x)\leq \circ(y)$. If the rounding function is *symmetric* (RZ or RN with a symmetrical choice in case of a tie), then a correctly rounded implementation preserves the symmetries of the function being evaluated. With other rounding functions, properties such as

$$
\begin{align}
	\text{RU}(a+b) & =-\text{RD}(-a-b) \\
	\text{RD}(a\times b) & =-\text{RU}((-a)\times b)
\end{align}
$$

can sometimes be useful for saving a change of rounding mode.

## Tools for Manipulating Floating-Point Errors

### Relative error due to rounding

We call the set of real numbers such that $\beta^{e_{\min}}\leq \left| x \right|\leq \Omega$ the *normal range*, and the set of real numbers such that $\left| x \right|<\beta^{e_{\min}}$ the *subnormal range*.

For a given rounding function $\circ$, when approximating to a nonzero real number $x$ by $\circ(x)$, the *relative error*

$$
	\epsilon(x)=\left|  \frac{x-\circ(x)}{x} \right| 
$$

is introduced. When $\circ(x)=x=0$, we consider that the relative error is $0$. We have

$$
	\epsilon(x)<
	\begin{cases}
		\dfrac{1}{2}\beta^{1-p}  & \text{if }\circ=\text{RN},\\
		\beta^{1-p} & \text{if }\circ \in \left\{ \text{RD,RU,RZ} \right\}  .
	\end{cases}
$$

The value $\dfrac{1}{2}\beta^{1-p}$ and $\beta^{1-p}$ is frequently used in numerical analysis, so we have a dedicated notation for them. The *unit roundoff* $\mathbf{u}$.

$$
	\mathbf{u}=\begin{cases}
		\dfrac{1}{2}\text{ulp}(1)  & =\dfrac{1}{2}\beta^{1-p} & \text{in round-to-nearest mode}, \\
		\text{ulp}(1)  & =\beta^{1-p} & \text{in directed rounding modes}.
	\end{cases}
$$

# Floating-Point Formats and Environment

The main focus in this chapter is the IEEE 754-2008 Standard for Floating-Point Arithmetic.

## The IEEE 754-2008 Standard

### Formats

This standard requires that the radix $\beta$ be 2 or 10, and that for all formats the minimum and maximum exponents obey the following relation:

$$
	e_{\min}=1-e_{\max}
$$

It defines several *interchange formats*, whose parameters are different, like binary16 (half precision) has $p=11,e_{\max}=+15$, while binary32 (single precision) has $p=24,e_{\max}=+127$, so they have different range and precision. A format is said to be an *arithmetic format* if all the mandatory operations defined by the standard are supported by the format.

Finally, the standard requires that conversions between any two supported formats must be implemented.

#### Binary interchange format encodings

A floating-point number is encoded using a 1-bit sign, a $W_{E}$-bit exponent field, and a $(p-1)$-bit field for the trailing significand. The "trailing significand" was mentioned in the discussion about "hidden bit convention", as a quick rewind, it says that the first bit of the significand of binary floating-point number is necessarily a "1" if the number is normal and a "0" if the number is subnormal, so no need to store that bit.

We define $E$ as the integer of exponent field, $S$ as the sign bit, $T$ as the integer whose representations consists of the bits of the trailing significand field. The binary encoding $(S,E,T)$ should be interpreted as follows: