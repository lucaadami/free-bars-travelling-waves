subroutine init_rng(s)
  implicit none
  integer, intent(in) :: s
  integer :: n, k
  integer, allocatable :: sd(:)
  call random_seed(size=n); allocate(sd(n))
  do k=1,n
     sd(k) = s + 37*k
  end do
  call random_seed(put=sd)
end subroutine
function rng01() result(x)
  implicit none
  real(8) :: x
  call random_number(x)
end function
