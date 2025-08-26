
import { sieveOfEratosthenes } from '../Maths/SieveOfEratosthenes'

function problem35(n) {
  if (n < 2) {
    throw new Error('Invalid input')
  }
  const list = sieveOfEratosthenes(n).filter(
    (prime) => !prime.toString().match(/[024568]/)
  )

  const result = list.filter((number, _idx, arr) => {
    const str = String(number)
    for (let i = 0; i < str.length; i++) {
      const rotation = str.slice(i) + str.slice(0, i)
      if (!arr.includes(Number(rotation))) {
        return false
      }
    }
    return true // If all rotations are prime, then the number is circular prime
  })

  return result.length + 2 // Add 2 to the result because the circular primes 2 & 5 were discarded
}

export { problem35 }
