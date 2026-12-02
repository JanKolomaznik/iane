#pragma once

#include <iane/config.hpp>

#include <cfloat>

namespace iane::patch {

/// Cost of an empty field entry. Any evaluated candidate replaces it.
inline constexpr float empty_cost = FLT_MAX;

/**
 * @brief The k best candidates of one query in ascending cost.
 * @tparam TCandidate Candidate type of the search space.
 * @tparam tK Number of kept candidates, at least one.
 *
 * Entries with empty_cost are empty and hold no meaningful candidate.
 * Non-empty entries are distinct. A field is a writable 2D view of this type
 * over the query grid; callers own it and may keep it between runs.
 */
template<class TCandidate, int tK = 1>
struct nearest {
	static_assert(tK > 0, "A field keeps at least one candidate");
	using candidate_t = TCandidate;
	static constexpr int k = tK;

	TCandidate candidate[tK]{};
	float cost[tK];

	/// Create an entry with all slots empty.
	IANE_DECL_HYBRID constexpr nearest()
	{
		for (int i = 0; i < tK; ++i) {
			cost[i] = empty_cost;
		}
	}

	/// Cost a new candidate must beat to enter the list.
	IANE_DECL_HYBRID constexpr float bound() const { return cost[tK - 1]; }

	/// Return whether the candidate is already stored in a non-empty slot.
	IANE_DECL_HYBRID constexpr bool holds(const TCandidate& aCandidate) const
	{
		for (int i = 0; i < tK && cost[i] < empty_cost; ++i) {
			if (candidate[i] == aCandidate) {
				return true;
			}
		}
		return false;
	}

	/**
	 * @brief Insert a candidate that is not yet stored, keeping ascending order.
	 * @return Whether the candidate entered the list.
	 */
	IANE_DECL_HYBRID constexpr bool insert(const TCandidate& aCandidate, float aCost)
	{
		if (!(aCost < cost[tK - 1])) {
			return false;
		}
		int slot = tK - 1;
		while (slot > 0 && aCost < cost[slot - 1]) {
			candidate[slot] = candidate[slot - 1];
			cost[slot] = cost[slot - 1];
			--slot;
		}
		candidate[slot] = aCandidate;
		cost[slot] = aCost;
		return true;
	}
};

} // namespace iane::patch
