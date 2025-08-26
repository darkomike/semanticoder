
const parityOutlier = (integers) => {
  let oddsCount = 0 // define counter for odd number(s)
  let evensCount = 0 // define counter for even number(s)
  let odd, even

  for (const e of integers) {
    if (!Number.isInteger(e)) {
      return null
    }
    if (e % 2 === 0) {
      even = e
      evensCount++
    } else {
      odd = e
      oddsCount++
    }
  }

  if (oddsCount === 0 || evensCount === 0) return null // array has only odd/even number(s)
  if (oddsCount > 1 && evensCount > 1) return null // array has more than one even and odd number

  return oddsCount === 1 ? odd : even
}

export { parityOutlier }
