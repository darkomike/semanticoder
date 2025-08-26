
export const factorialize = (num) => {
  let result = 1
  while (num > 1) {
    result *= num // or result = result * num;
    num-- // decrement 1 at each iteration
  }
  return result
}
