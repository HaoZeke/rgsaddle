program test_assign_only
  implicit none

  character(len=32) :: which
  if (command_argument_count() /= 1) then
    write(*, '(a)') 'FAIL usage: test_assign_only band|minmode|pafi|ohtst'
    stop 2
  end if
  call get_command_argument(1, which)
  select case (trim(which))
  case ('band')
    call assign_band_only()
  case ('minmode')
    call assign_minmode_only()
  case ('pafi')
    call assign_pafi_only()
  case ('ohtst')
    call assign_ohtst_only()
  case default
    write(*, '(a)') 'FAIL unknown handle'
    stop 2
  end select
  write(*, '(a)') 'FAIL assignment returned'
  stop 3

contains

  subroutine assign_band_only()
    use rgsaddle, only: band_handle
    type(band_handle) :: a, b
    b = a
  end subroutine assign_band_only

  subroutine assign_minmode_only()
    use rgsaddle, only: minmode_handle
    type(minmode_handle) :: a, b
    b = a
  end subroutine assign_minmode_only

  subroutine assign_pafi_only()
    use rgsaddle, only: pafi_handle
    type(pafi_handle) :: a, b
    b = a
  end subroutine assign_pafi_only

  subroutine assign_ohtst_only()
    use rgsaddle, only: ohtst_handle
    type(ohtst_handle) :: a, b
    b = a
  end subroutine assign_ohtst_only

end program test_assign_only
