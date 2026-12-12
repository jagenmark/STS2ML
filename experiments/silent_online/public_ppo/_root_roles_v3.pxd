cdef object _number(object value)
cdef void _check_numbers(dict fields) except *
cdef object _card(dict row)
cdef object _relic(dict row)
cdef object _power_rows(object rows)
cdef object _enemy(object slot, dict row)
