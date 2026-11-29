#pragma once

namespace iane::math {

//------------------------------------------------------------
// Binary + and -
//------------------------------------------------------------

/// @brief Add corresponding components using their common type.
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr auto
operator+(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	using R = std::common_type_t<TElement, TOther>;
	vector<R, tN> out(aFirst);
	out += aSecond;
	return out;
}

/// @brief Subtract corresponding components using their common type.
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr auto
operator-(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	using R = std::common_type_t<TElement, TOther>;
	vector<R, tN> out(aFirst);
	out -= aSecond;
	return out;
}

//------------------------------------------------------------
// Scalar multiplication
//------------------------------------------------------------

/// @brief Multiply every component by a scalar.
template<typename TScalar, typename TElement, int tN>
IANE_DECL_HYBRID constexpr auto
operator*(TScalar aScalar, const vector<TElement, tN> &aV)
{
	using R = decltype(aScalar * aV[0]);
	vector<R, tN> out;
	for (int i = 0; i < tN; ++i) {
		out[i] = aScalar * aV[i];
	}
	return out;
}

/// @brief Multiply every component by a scalar.
template<typename TScalar, typename TElement, int tN>
IANE_DECL_HYBRID constexpr auto
operator*(const vector<TElement, tN> &aV, TScalar aScalar)
{
	return aScalar * aV;
}

//------------------------------------------------------------
// Relational operators
//------------------------------------------------------------

/// @brief Return true when every pair of corresponding components is equal.
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr bool
operator==(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	for (int i = 0; i < tN; ++i) {
		if (aFirst.mElements[i] != aSecond.mElements[i]) {
			return false;
		}
	}
	return true;
}

/// @brief Return true when at least one pair of corresponding components differs.
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr bool
operator!=(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	return !(aFirst == aSecond);
}

/**
 * @brief Strict component-wise less-than: a[i] < b[i] for all i.
 */
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr bool
less(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	for (int i = 0; i < tN; ++i) {
		if (aFirst.mElements[i] >= aSecond.mElements[i]) {
			return false;
		}
	}
	return true;
}

/// @brief Require every component to be strictly smaller; this is not lexicographic ordering.
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr bool
operator<(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	return less(aFirst, aSecond);
}

/// @brief Require every component to be less than or equal to its counterpart.
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr bool
operator<=(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	for (int i = 0; i < tN; ++i) {
		if (aFirst.mElements[i] > aSecond.mElements[i]) {
			return false;
		}
	}
	return true;
}

/// @brief Require every component to be greater than or equal to its counterpart.
template<typename TElement, typename TOther, int tN>
IANE_DECL_HYBRID constexpr bool
operator>=(const vector<TElement, tN> &aFirst, const vector<TOther, tN> &aSecond)
{
	return aSecond <= aFirst;
}

} // namespace iane::math
